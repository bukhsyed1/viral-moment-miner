# Run Viral Moment Miner locally — step by step

## The short answer

Yes, basically what you said — with two corrections:

1. **Ollama alone cannot run a skill.** Ollama is just the model
   (chat). It cannot read files, run Python, or cut audio on its own.
   You need an *agent* in front of it that can do those things.
2. **This skill makes audio clips, not finished video Shorts.** It
   finds the viral moment and cuts a clean WAV (5 / 10 / 30 s, etc).
   Building the video Short (B-roll, captions, publishing) is a
   separate step after you pick a clip.

## Option A — No LLM at all (fastest test, 2 minutes)

The script needs no model, no tokens, no internet.

```bash
# On the LPPC (or any PC), in the skill folder:
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
# ffmpeg must be on PATH. Whisper model: place whisper-small in
# ~/workspace/models/whisper-small, or pass --model <dir>

.venv/bin/python scripts/mine.py song.wav --genre viking \
  --title "None Shall Follow" --duration 10 \
  --out out/song --cut-top 2
```

You get `out/song/candidates.json`, `out/song/report.md`, and
`out/song/clips/` with the cut WAVs. Ask the duration first in
your head: `--duration 10`, `--durations 5,10,30`, or
`--ask-duration` to be prompted (2 / 5 / 10 / 15 / 30 / 45 s,
or a custom 2–60 s).

## Option B — Ollama + an agent (what you asked about)

1. **Load the model in Ollama (LPPC):**
   ```bash
   ollama serve
   ollama pull qwen3.8:27b
   # Second choice: ollama pull mistral-small:24b
   ```
   Qwen3.8 27B is ~18 GB, fits your RX 7900 XTX (24 GB VRAM).
   Check it answers: `ollama run qwen3.8:27b "say hi"`

2. **Put an agent in front of Ollama.** Ollama alone has no file
   or shell access. Use one of these, pointed at Ollama's
   OpenAI-compatible endpoint `http://localhost:11434/v1`:
   - **Claude Code / OpenCode / similar CLI agent** — set its model
     to Ollama / LiteLLM, give it a working folder.
   - **Open WebUI** — chat UI on top of Ollama, with Tools /
     Pipelines for file/shell access.
   - **LiteLLM as a bridge** — one OpenAI-compatible front door,
     Ollama behind it, so tools only learn one interface.
   - **LM Studio instead of Ollama** — same idea, its local server
     is `http://localhost:1234/v1`.

3. **Give the agent the skill:**
   ```bash
   cp -r viral-moment-miner ~/.claude/skills/
   # or the equivalent skills folder for your agent
   ```
   Restart the agent so it loads SKILL.md.

4. **Give it the WAV and ask, in plain words:**
   > "Use viral-moment-miner on song.wav, Viking, 10 seconds.
   > Show me the top 4 with their Viral Scores, and cut the top 2."

   The agent should then: ask the duration if you did not give
   one, run `scripts/mine.py` with that duration, read
   `report.md`, and show you the ranked table + clips. It does
   NOT upload the song anywhere — transcription is local.

5. **You pick one clip.** Only then build the video Short from
   that clip (B-roll, captions, scheduling — separate skill).

## Local agents you can install (not just a web UI)

Yes — you can create/install one. The agent is a separate program
from Ollama. Ollama = the model. The agent = the program that reads
files, runs commands, and uses skills.

**Best for this skill: OpenCode (free, open-source, MIT).**
Terminal agent, same idea as Claude Code, built to take any model.
It finds Ollama models itself and can run `scripts/mine.py`.

```bash
# 1. Install OpenCode
curl -fsSL https://opencode.ai/install | bash
# Windows: install Node.js first, then the same install, or use winget

# 2. Pull the model (LPPC)
ollama pull qwen3.8:27b

# 3. Launch it against Ollama — one command, no config file needed
ollama launch opencode --model qwen3.8:27b
```

Then, in the OpenCode folder with your song + skill:
```bash
cp -r viral-moment-miner ~/.claude/skills/
# or put the skill in the agent's skills folder for your setup
cd <folder-with-song.wav>
opencode
# then ask: "Use viral-moment-miner on song.wav, Viking, 10 seconds"
```

**Other local agents that work the same way:**
- **Claude Code** — `ollama launch claude` (same one-command setup)
- **Codex --oss** — OpenAI's open-source agent, `ollama launch codex`
- **Cline** — in VS Code, or a desktop app; good if you live in an editor
- **Open WebUI** — browser chat UI on top of Ollama; good for
  chatting, weaker for running scripts — use it for chat, OpenCode
  for this skill. Add Pipelines/Tools if you want it to run commands.
- **Agent Cockpit** — a browser UI on top of OpenCode, if you want
  both: web UI + a real agent underneath.

Your bigger AIOS plan (Hermes as the agent brain + Open WebUI for
voice + n8n for schedules) is the full Jarvis-style version of this.
OpenCode is the quick version: install it today, use it for the
viral skill, and keep AIOS for later.

## Talk to it by voice (chat / talking agent)

Yes. Two levels:

**1. Talking chat (easiest) — Open WebUI.**
Install Open WebUI (Docker), connect it to Ollama. It already
ships Whisper built in — Admin Panel → Settings → Audio, STT =
Whisper, TTS = local Piper or Kokoro. Then hit the mic button /
Call mode and talk to Qwen. This is chat + voice, but it will NOT
run `mine.py` by itself — add a Tool/Pipeline for that, or use
OpenCode for the work.

**2. Talking agent that does the work — Pipecat / PATY.**
Voice loop = Whisper (hear) → Ollama model (think) → Piper/Kokoro
(speak). PATY is the one-command version:
`uv tool install paty && paty run` — config `stt: whisper`,
`llm: ollama`, `tts: kokoro/piper`. This is the voice loop in
your AIOS plan (Open WebUI for voice chat, Pipecat for the loop).

OpenCode itself has no built-in voice — talk to it through
Open WebUI or Pipecat, or use Windows dictation into the terminal.

## Jarvis UI — would it work?

Careful: "Jarvis" is a name used by many different projects, not
one product. The main local one people mean is **JarvisAi
(PanPenek/JarvisAi on GitHub)** — a fully local voice assistant
with an Iron Man web UI, Whisper STT, Kokoro TTS, Ollama LLM,
31 built-in tools. Yes, it would work for talking/chat:
Windows 10/11, Python 3.11+, Ollama, `install.bat`, web UI at
http://localhost:7860.

Caveat for the viral skill: Jarvis is a voice/desktop assistant,
not a coding agent like OpenCode. It does not load SKILL.md
natively — you would need to add a custom tool to run
`scripts/mine.py`. OpenCode is still the better pick for that
job; Jarvis is the better pick if you mainly want to talk to it.

Send the link to the Jarvis you saw, and I will check that exact
one before you install it.

## If it does not work

- Agent says it cannot run a script / cannot see the file: the
  agent has no shell/file access — that is the harness, not the
  model. Use Option A, or switch to a CLI agent (Claude Code /
  OpenCode) that does have shell access.
- Agent invents timestamps instead of running the script: tell it
  "run scripts/mine.py, do not guess boundaries" — the skill
  forbids claiming a boundary it did not measure.
- Ollama is slow / out of memory: use Q4_K_M (the Ollama default),
  keep context short, close other GPU apps. A 27B at Q4 is ~18 GB;
  Q8 will not fit in 24 GB.
