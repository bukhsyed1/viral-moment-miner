# Viral Moment Miner

**Version 1.2.0** — Viral Score 0–100, duration picker (2 / 5 / 10 / 15 / 30 / 45 s or custom), local-model run guide.

Find the viral part of a song — and cut it where a human would cut it.

Given a WAV / MP3 / MP4, it returns the top 4 boundary-safe viral-moment
candidates (5 / 10 / 15 / 30 / 45 s, smaller preferred). Every candidate
starts on a lyric-line start and ends on a lyric-line end, verified
against a word-level transcription. **It never starts or ends
mid-sentence, mid-phrase, or mid-riff.** Windows with no clean boundary
are rejected, not silently trimmed.

Built for Nebula Audio USA (Vexa Vertex, Talia Ash) and Onyx Break
(Brazilian phonk, techno, deep house), but genre-agnostic: scoring
weights differ per lane — a phonk drop is not scored like a Viking
chorus.

## Install

Works in Claude Code, Antigravity / Gemini CLI, Muse, or any agent
that loads skills from a folder (SKILL.md format).

```bash
# 1. Copy the skill into your skills folder, e.g. Claude Code:
cp -r viral-moment-miner ~/.claude/skills/
# Antigravity / Gemini CLI: copy to your skills directory and restart the agent.

# 2. System dependency
# ffmpeg + ffprobe on PATH (https://ffmpeg.org/download.html)

# 3. Python dependencies (in a venv — do not install system-wide)
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 4. Whisper model (local, free — no account, no upload)
# Any CTranslate2 Whisper model works. whisper-small is the tested default:
#   https://huggingface.co/Systran/faster-whisper-small
# Place the model dir (config.json, model.bin, tokenizer.json, vocabulary.txt)
# at ~/workspace/models/whisper-small or pass --model <dir>.
```

## Usage

```bash
# Viking / dark-fantasy track — ask the duration first, then pass it in
python scripts/mine.py song.wav --genre viking --title "Song Title" --out out/song --cut-top 2 --duration 10
# One length: --duration 10 · several: --durations 5,10,30 · prompt: --ask-duration
# Choices: 2 / 5 / 10 / 15 / 30 / 45 s, or any custom 2–60 s. No flag = 5, 10, 15, 30, 45 s.
# Note: a clip is never cut mid-line to hit an exact number — a 2 s ask
# usually returns the shortest clean line (about 4–6 s).

# Phonk / techno (drop scoring)
python scripts/mine.py track.wav --genre phonk --out out/track
python scripts/mine.py track.wav --genre techno --out out/track

# Other lanes
python scripts/mine.py track.wav --genre dark-country --out out/track
python scripts/mine.py track.wav --genre hard-rock --out out/track
python scripts/mine.py track.wav --genre deep-house --out out/track

# Reuse existing word timestamps instead of transcribing
python scripts/mine.py song.wav --no-transcribe --transcript words.json --genre viking
# words.json: [{"start": 2.92, "end": 3.10, "text": "No"}, ...]
```

## Output

```
out/song/
  candidates.json   ranked candidates + score breakdown + rejected windows
  report.md         human-readable version of the same
  clips/            only with --cut-top N: ffmpeg-cut WAVs of the top N
```

Each candidate: `start`, `end`, `duration`, `lyrics`, `score`,
`score_100` (Viral Score 0–100), `grade` (A–F), `verdict`,
`breakdown` (quotability / repetition / energy_jump / opening / drop),
`breakdown.breakdown_pts` (the same, in points adding to ~`score_100`),
`boundary` (which lyric lines it starts/ends on).

**Viral Score:** 80–100 = A Strong hook — cut this first; 70–79 = B
Good hook; 60–69 = C Usable; 50–59 = D Weak; under 50 = F Skip.
Calibrated on No Hall Will Take Me: best window 82/A, next three
73–75/B, opening 80/A. A proxy score, not a virality guarantee.

## How it works (short version)

1. `ffprobe` the file.
2. Word-level transcription with faster-whisper (`word_timestamps=True`,
   60 s chunks, 5 s overlap, **`vad_filter=False`** — Silero VAD drops
   sung vocals in music; verified on the test track).
3. Group words into lyric lines (gap > 0.9 s = line break).
4. Audio features with librosa (RMS energy, onset density).
5. Score windows per genre profile; snap to lyric-line boundaries;
   reject windows with no clean boundary; deduplicate; rank top 4.
6. Prefer shorter clips.

Full design, measurements and sources: `DESIGN.md`.

## Use it with a local model (Ollama / LM Studio) — v1.2.0

The skill has two parts, and both already run locally:

1. **The script (`scripts/mine.py`) needs no LLM at all.** It is plain
   Python + ffmpeg + faster-whisper + librosa, all local, no account,
   no key, no upload, no paid API — verified: the script makes zero
   network / API calls. Run it on any PC:
   ```bash
   python scripts/mine.py song.wav --genre viking --duration 10 --out out/song
   ```
   That works with no model running, no tokens spent.

2. **The agent part (reading SKILL.md, asking the duration, showing
   the ranked table) needs an LLM — and that LLM can be local too.**
   The skill is just a folder of Markdown + Python, so any local
   agent that loads skills from a folder can use it:
   - **Ollama (your LPPC):** start Ollama, pull a model, point your
     agent at it. Example:
     ```bash
     ollama serve
     ollama pull qwen2.5:14b   # good balance on a 7900 XTX; use :7b if RAM is tight
     ```
     Then use an agent that talks to Ollama's OpenAI-compatible
     endpoint (`http://<LPPC-IP>:11434/v1`) — e.g. Open WebUI, or
     Claude Code / Antigravity via LiteLLM as the bridge (one
     OpenAI-compatible front door, Ollama behind it; see the LiteLLM
     note in your AIOS plan). Copy `viral-moment-miner/` into that
     agent's skills folder and ask it the same way: "find the viral
     moment in this song, 10 seconds".
   - **LM Studio (your LPPC):** load a model, start its local server
     (`http://localhost:1234/v1`), point the same kind of agent at it.
   - **What the local model does well:** ask the duration, run the
     script, read `report.md`, present the top 4. **What stays with
     a stronger model / you:** the final ear check — a small local
     model can misread a lyric or a score, so verify the first/last
     words of a cut clip before publishing, exactly as in SKILL.md —
     Verification.

   If Ollama is not running, the script in (1) still works — start
   Ollama only when you want the agent to drive it for you.

   **Best local model for this skill, 24–27B (checked 2026-11-29):**
   **Qwen3.8 27B first** — `ollama run qwen3.8:27b`, ~18 GB, 256K
   context, Apache 2.0, native tool calling, top open-weight tool
   caller in its size class (BFCL-v4 27B 0.685). It fits a 24 GB card
   (RX 7900 XTX) with room for context. **Second: Mistral Small 3.2
   24B** — `ollama run mistral-small:24b`, ~14 GB Q4_K_M, ~37 tok/s
   on a 7900 XTX, native function calling. **Avoid Gemma 3 27B as
   the agent brain** — strong general chat, but no native tool
   template, so tool reliability is weaker.

## Two known gotchas (documented, not hidden)

- **faster-whisper 1.2.1 + PyAV 19 is broken** (`av.open() …
  metadata_errors`). The script decodes audio with the `ffmpeg`
  binary to a numpy array, bypassing PyAV. Alternatively pin `av<19`.
- **Whisper's VAD must stay off for songs.** The bundled
  `transcribe_chunks.py` helper hardcodes `vad_filter=True` and on
  the test track returned only 19 s of a 3:47 song. This script does
  not use that helper for songs.

## Verify before you publish a clip

Re-transcribe each cut clip and confirm its first word is the first
word of the claimed lyric line and its last word is the last word.
Confirm duration with `ffprobe`. See `SKILL.md` — Verification.

## License

MIT — see `LICENSE`.
