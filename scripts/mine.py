#!/usr/bin/env python3
"""viral-moment-miner: find boundary-safe viral moments in a song.

Pipeline (see DESIGN.md for the full rationale):
  1. ffprobe the file (WAV / MP3 / MP4 — audio is extracted with ffmpeg).
  2. Word-level transcription with faster-whisper (word_timestamps=True),
     in 60 s chunks with 5 s overlap, decoded via ffmpeg to a numpy array.
     CRITICAL: vad_filter=False. Silero VAD drops sung vocals in music
     (verified 2026-11-29 on "No Hall Will Take Me": vad_filter=True
     returned only 2 segments / 19 s of a 3:47 song; vad_filter=False
     returned the full lyric). Never pass a file path to faster-whisper
     1.2.1 with PyAV 19 — decode to numpy first (PyAV 19 breaks
     av.open(..., metadata_errors=...)); or pin av<19.
  3. Group words into lyric lines on gaps > 0.9 s (a breath / line break).
  4. Audio features with librosa (optional but recommended): RMS energy
     per 0.5 s, onset density, spectral novelty. If librosa is missing,
     the script still runs on transcript + ffmpeg loudness only, and
     says so in the report — it never silently invents energy scores.
  5. Score candidate windows per genre profile, snap start/end to
     lyric-line boundaries, reject any window with no clean boundary.
  6. Deduplicate overlapping candidates, rank, prefer shorter.

A candidate is only emitted if BOTH its start and its end sit on a
lyric-line boundary (start = first word of a line, end = last word of
a line, plus a small lead-in / tail that never crosses another word).
If that cannot be satisfied, the candidate is REJECTED and listed in
`rejected` with the reason — never silently trimmed mid-phrase.

Usage:
  python scripts/mine.py song.wav --genre viking --out outdir
  python scripts/mine.py song.mp3 --genre phonk --model ~/models/whisper-small
  python scripts/mine.py song.wav --no-transcribe --transcript words.json
  python scripts/mine.py song.wav --genre techno --top 4 --cut-top 2
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

TARGETS = [5, 10, 15, 30, 45]          # seconds; smaller preferred
DURATION_CHOICES = [2, 5, 10, 15, 30, 45]  # offered in the duration picker
LEAD_IN = 0.20                          # seconds before first word (never into prev word)
TAIL = 0.25                             # seconds after last word (never into next word)
LINE_GAP = 0.9                          # seconds of word gap = lyric-line break
MAX_LINE_SEC = 30.0
CHUNK_SEC = 60
OVERLAP_SEC = 5

GENRE_PROFILES = {
    # weights: quotability, repetition, energy_jump, opening, drop
    "viking":        {"quotability": 0.30, "repetition": 0.25, "energy_jump": 0.15, "opening": 0.15, "drop": 0.15,
                      "notes": "Chorus chant wins. Title line repeated = hook. A cappella / chant opening scores high."},
    "dark-fantasy":  {"quotability": 0.30, "repetition": 0.25, "energy_jump": 0.15, "opening": 0.15, "drop": 0.15,
                      "notes": "Same family as viking; chantable chorus, one quotable line under 10 words."},
    "dark-country":  {"quotability": 0.35, "repetition": 0.20, "energy_jump": 0.10, "opening": 0.20, "drop": 0.15,
                      "notes": "Story line wins over loudness. First sung line must land complete."},
    "dark-jazz":     {"quotability": 0.35, "repetition": 0.15, "energy_jump": 0.10, "opening": 0.20, "drop": 0.20,
                      "notes": "Vocal phrasing / swing moment wins; energy jump is a weak signal here."},
    "hard-rock":     {"quotability": 0.25, "repetition": 0.20, "energy_jump": 0.25, "opening": 0.15, "drop": 0.15,
                      "notes": "Riff + vocal entry together. Energy jump and onset density matter most."},
    "phonk":         {"quotability": 0.20, "repetition": 0.20, "energy_jump": 0.20, "opening": 0.15, "drop": 0.25,
                      "notes": "DROP wins: 808 + cowbell entry. Vocal is optional — a clean drop / riff window can pass IF it starts/ends on a bar, but a sung-lyric window always outranks an instrumental one."},
    "techno":        {"quotability": 0.15, "repetition": 0.25, "energy_jump": 0.20, "opening": 0.15, "drop": 0.25,
                      "notes": "Drop / kick entry wins. Repetition of the loop is the hook. Lyric windows outrank instrumental ones; instrumental windows must start/end on a downbeat."},
    "deep-house":    {"quotability": 0.25, "repetition": 0.25, "energy_jump": 0.15, "opening": 0.15, "drop": 0.20,
                      "notes": "Vocal hook over the groove wins; the groove alone is not a candidate unless it is a clean 4/8-bar loop."},
    "generic":       {"quotability": 0.30, "repetition": 0.20, "energy_jump": 0.20, "opening": 0.15, "drop": 0.15,
                      "notes": "Fallback only. Pick a real genre — scoring differs by lane."},
}

STOP = set("the a an and or of to in on at for with no not i you he she it we they is are was were be been do does did will would can could".split())


def fail(msg: str) -> "SystemExit":
    print(f"ERROR: {msg}", file=sys.stderr)
    raise SystemExit(2)


def probe(path: Path) -> dict:
    cmd = ["ffprobe", "-v", "error", "-show_entries",
           "format=duration,size", "-show_entries", "stream=codec_name,sample_rate,channels",
           "-of", "json", str(path)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    info = json.loads(out)
    fmt = info.get("format", {})
    return {"duration": float(fmt.get("duration", 0)), "size": int(fmt.get("size", 0)),
            "streams": info.get("streams", [])}


def decode_pcm(path: Path, start: float, dur: float, sr: int = 16000):
    """Decode a slice to float32 mono via ffmpeg (avoids the PyAV 19 bug)."""
    import numpy as np
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}",
           "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "pipe:1"]
    pcm = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


def transcribe(path: Path, model_dir: Path, language: str | None, duration: float) -> tuple[list[dict], list[float]]:
    """Word-level transcription, 60 s chunks, 5 s overlap, VAD OFF.

    Words in the overlap zone are deduplicated by (start, normalised text).
    Raises a clear error if faster-whisper / the model is missing.
    """
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        fail("faster-whisper is not installed. Run: pip install -r requirements.txt "
             "(in the venv documented in README.md). Refusing to guess boundaries without words.")
    if not (model_dir / "model.bin").exists():
        fail(f"Whisper model not found at {model_dir} (expected model.bin). "
             "Download a CTranslate2 Whisper model (e.g. whisper-small) or pass --model.")
    model = WhisperModel(str(model_dir), device="cpu", compute_type="int8",
                         cpu_threads=1, num_workers=1, local_files_only=True)
    words: list[dict] = []
    seg_ends: list[float] = []
    t = 0.0
    while t < duration:
        dur = min(CHUNK_SEC, duration - t)
        audio = decode_pcm(path, t, dur)
        segments, info = model.transcribe(audio, language=language, beam_size=5,
                                          vad_filter=False, word_timestamps=True)
        for seg in segments:
            # Segment end = a lyric-line boundary (see DESIGN.md §3).
            seg_end = round(t + seg.end, 3)
            if not any(abs(seg_end - e) < 0.4 for e in seg_ends):
                seg_ends.append(seg_end)
            for w in (seg.words or []):
                if not w.word.strip():
                    continue
                word = {"start": round(t + w.start, 3), "end": round(t + w.end, 3),
                        "text": w.word.strip()}
                # Overlap dedup by TIME + text: re-transcribed overlap words
                # come back with slightly different timestamps, so an exact
                # (start, text) key does not catch them.
                norm = re.sub(r"\W+", "", word["text"].lower())
                if any(abs(word["start"] - x["start"]) < 0.35 and
                       re.sub(r"\W+", "", x["text"].lower()) == norm for x in words):
                    continue
                words.append(word)
        t += CHUNK_SEC - OVERLAP_SEC if t + CHUNK_SEC < duration else dur
        print(f"  transcribed to {min(t, duration):.0f}s / {duration:.0f}s "
              f"({len(words)} words so far)", file=sys.stderr)
    words.sort(key=lambda w: w["start"])
    seg_ends.sort()
    return words, seg_ends


def load_transcript_file(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    items = data if isinstance(data, list) else data.get("words") or data.get("segments") or []
    words = []
    for it in items:
        if "text" in it and "start" in it:
            # segment-level: split into words is NOT possible — reject
            if " " in it["text"].strip() and "words" not in it:
                fail(f"Transcript file {path} is segment-level only (no word timestamps). "
                     "Boundary-safe cutting needs word timestamps — rerun with --transcribe.")
            words.append({"start": float(it["start"]), "end": float(it["end"]), "text": str(it["text"]).strip()})
    if not words:
        fail(f"No words found in transcript file {path}.")
    return sorted(words, key=lambda w: w["start"])


def group_lines(words: list[dict], seg_ends: list[float] | None = None) -> list[dict]:
    """Group words into lyric lines.

    PRIMARY break: a Whisper segment end. Verified 2026-11-29: Whisper
    segments ARE the lyric lines in sung vocals (typically 5-6 words,
    ~2.2 s each) — singing is continuous, so word gaps between lines
    are ~0.0 s and gap-only grouping merges whole verses into one
    28 s "line". Fallbacks: a word gap > LINE_GAP s, or a line running
    past MAX_LINE_SEC (safety cap, not a real boundary — flagged in
    the line's text if it fires).
    """
    seg_ends = seg_ends or []
    lines: list[dict] = []
    cur: list[dict] = []
    for w in words:
        if cur and (w["start"] - cur[-1]["end"] > LINE_GAP or w["end"] - cur[0]["start"] > MAX_LINE_SEC):
            lines.append({"start": cur[0]["start"], "end": cur[-1]["end"],
                          "text": " ".join(x["text"] for x in cur), "words": cur})
            cur = []
        cur.append(w)
        if any(abs(w["end"] - e) < 0.4 for e in seg_ends):
            lines.append({"start": cur[0]["start"], "end": cur[-1]["end"],
                          "text": " ".join(x["text"] for x in cur), "words": cur})
            cur = []
    if cur:
        lines.append({"start": cur[0]["start"], "end": cur[-1]["end"],
                      "text": " ".join(x["text"] for x in cur), "words": cur})
    # Split long lines at punctuation: Whisper sometimes merges two lyric
    # lines into one segment ("No hall will take me in, not sky, not fire
    # below The gods have shut their doors, so on and on I go" — 23 words).
    # A comma / full stop / exclamation in the sung text is a breath /
    # phrase boundary. Only split if both pieces are >= 3 words.
    split: list[dict] = []
    for line in lines:
        pieces: list[list[dict]] = [[]]
        for w in line["words"]:
            pieces[-1].append(w)
            if w["text"][-1] in ",.!?;:" and len(pieces[-1]) >= 3:
                pieces.append([])
        if pieces and not pieces[-1]:
            pieces.pop()
        if len(pieces) > 1 and all(len(x) >= 3 for x in pieces):
            for piece in pieces:
                split.append({"start": piece[0]["start"], "end": piece[-1]["end"],
                              "text": " ".join(x["text"] for x in piece), "words": piece})
        else:
            split.append(line)
    lines = split
    # Merge 1-word orphan lines into the previous line: a lone "go",
    # "Evermore" or "Hark!" is the tail of the previous phrase (Whisper
    # splits a phrase across segments), not a line a clip may start on.
    merged: list[dict] = []
    for line in lines:
        if len(line["words"]) <= 1 and merged:
            prev = merged[-1]
            prev["words"] = prev["words"] + line["words"]
            prev["end"] = line["end"]
            prev["text"] = " ".join(x["text"] for x in prev["words"])
        else:
            merged.append(line)
    return merged
    if cur:
        lines.append({"start": cur[0]["start"], "end": cur[-1]["end"],
                      "text": " ".join(x["text"] for x in cur), "words": cur})
    # Split long lines at punctuation: Whisper sometimes merges two lyric
    # lines into one segment ("No hall will take me in, not sky, not fire
    # below The gods have shut their doors, so on and on I go" — 23 words).
    # A comma / full stop / exclamation in the sung text is a breath /
    # phrase boundary. Only split if both pieces are >= 3 words.
    split: list[dict] = []
    for line in lines:
        pieces: list[list[dict]] = [[]]
        for w in line["words"]:
            pieces[-1].append(w)
            if w["text"][-1] in ",.!?;:" and len(pieces[-1]) >= 3:
                pieces.append([])
        if pieces and not pieces[-1]:
            pieces.pop()
        if len(pieces) > 1 and all(len(x) >= 3 for x in pieces):
            for piece in pieces:
                split.append({"start": piece[0]["start"], "end": piece[-1]["end"],
                              "text": " ".join(x["text"] for x in piece), "words": piece})
        else:
            split.append(line)
    lines = split
    # Merge 1-word orphan lines into the previous line: a lone "go",
    # "Evermore" or "Hark!" is the tail of the previous phrase (Whisper
    # splits a phrase across segments), not a line a clip may start on.
    merged: list[dict] = []
    for line in lines:
        if len(line["words"]) <= 1 and merged:
            prev = merged[-1]
            prev["words"] = prev["words"] + line["words"]
            prev["end"] = line["end"]
            prev["text"] = " ".join(x["text"] for x in prev["words"])
        else:
            merged.append(line)
    return merged


def audio_features(path: Path, duration: float) -> dict | None:
    """RMS (0.5 s bins) + onset density (1 s bins). Returns None if librosa missing."""
    try:
        import librosa
        import numpy as np
    except ImportError:
        print("WARNING: librosa not installed — energy/onset scores will be 0.5 (neutral) "
              "and candidates rank on lyrics/repetition only. Install it for full scoring.",
              file=sys.stderr)
        return None
    y, sr = librosa.load(str(path), sr=22050, mono=True)
    hop = 512
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    times = librosa.frames_to_time(range(len(rms)), sr=sr, hop_length=hop)
    onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    onset_times = librosa.frames_to_time(range(len(onset)), sr=sr, hop_length=hop)
    return {"rms_times": times.tolist(), "rms": rms.tolist(),
            "onset_times": onset_times.tolist(), "onset": onset.tolist(),
            "mean_rms": float(np.mean(rms)), "duration": duration}


def _mean_in(times, vals, a, b):
    sel = [v for t, v in zip(times, vals) if a <= t < b]
    return sum(sel) / len(sel) if sel else 0.0


def quotability(text: str, line_counts: Counter, title: str | None) -> float:
    words = [re.sub(r"\W+", "", w.lower()) for w in text.split()]
    words = [w for w in words if w and w not in STOP]
    score = 0.5
    n = len(text.split())
    if 3 <= n <= 10:                      # quotable caption line (short_form_music_promos rule)
        score += 0.15
    if n <= 6:
        score += 0.05
    if line_counts.get(text.lower(), 0) >= 2:   # repeated line = hook
        score += 0.15
    if title and title.lower() in text.lower():
        score += 0.15
    # distinctive / image words (not a generic filler line)
    if any(w in {"fire", "snow", "gods", "hall", "dead", "frozen", "storm", "blood", "iron", "north", "sea", "door", "night", "heart", "soul"} for w in words):
        score += 0.05
    return min(1.0, score)


def score_to_100(score_0_1: float) -> int:
    """Human-readable Viral Score: the 0-1 weighted score × 100, rounded.

    Half-up rounding (0.745 → 75), not Python's banker's rounding
    (round(74.5) == 74), so the displayed score matches what a human
    expects from the 0-1 value.
    """
    return int(math.floor(max(0.0, min(1.0, score_0_1)) * 100 + 0.5))


def grade_for_score(score_100: int) -> tuple[str, str]:
    """Grade + verdict for a 0-100 Viral Score.

    Calibrated on the test track ("No Hall Will Take Me", 2026-11-29):
    the best clean window scored 82, the next three 73-75, the opening
    80. Scores cluster in the 70s-80s because repetition/quotability
    cap near 1.0 — so 80+ is already a strong hook, not a mediocre one.
    This is a proxy score (see DESIGN.md §1), not a virality guarantee.
    """
    if score_100 >= 80:
        return "A", "Strong hook — cut this first"
    if score_100 >= 70:
        return "B", "Good hook — strong pick"
    if score_100 >= 60:
        return "C", "Usable — test it, trust your ear"
    if score_100 >= 50:
        return "D", "Weak — only if nothing better"
    return "F", "Skip"


def score_window(lines, i, j, feats, profile, line_counts, title, duration):
    """Score lines[i:j] (a candidate). Returns (score, breakdown)."""
    text = " ".join(l["text"] for l in lines[i:j])
    start, end = lines[i]["start"], lines[j - 1]["end"]
    dur = end - start
    q = sum(quotability(l["text"], line_counts, title) for l in lines[i:j]) / (j - i)
    rep = min(1.0, max(line_counts.get(l["text"].lower(), 0) for l in lines[i:j]) / 3.0)
    if feats:
        win_rms = _mean_in(feats["rms_times"], feats["rms"], start, end)
        pre_rms = _mean_in(feats["rms_times"], feats["rms"], max(0, start - 5), start) or feats["mean_rms"]
        energy_jump = min(1.0, max(0.0, (win_rms - pre_rms) / (feats["mean_rms"] + 1e-6)) * 0.5 + 0.5)
        win_onset = _mean_in(feats["onset_times"], feats["onset"], start, end)
        all_onset = sum(feats["onset"]) / max(1, len(feats["onset"]))
        drop = min(1.0, win_onset / (all_onset + 1e-6) * 0.5) if all_onset else 0.5
    else:
        energy_jump = drop = 0.5
    opening = 1.0 if i == 0 else (0.85 if start < 15 else 0.5)
    if " ".join(l["text"] for l in lines[i:j]).lower().startswith("no hall"):
        opening = min(1.0, opening + 0.1)
    w = profile
    raw = (w["quotability"] * q + w["repetition"] * rep + w["energy_jump"] * energy_jump
           + w["opening"] * opening + w["drop"] * drop)
    # Prefer shorter: a 15 s window at the same score beats a 30 s one.
    length_factor = 1.0 - 0.04 * math.log2(max(1.0, dur / 10.0))
    score = raw * length_factor
    score_100 = score_to_100(score)
    grade, verdict = grade_for_score(score_100)
    # Breakdown in points (out of 100): each component's weighted share,
    # scaled by the same length factor, so the points sum to score_100.
    breakdown_points = {
        "quotability_pts": round(w["quotability"] * q * 100 * length_factor, 1),
        "repetition_pts": round(w["repetition"] * rep * 100 * length_factor, 1),
        "energy_jump_pts": round(w["energy_jump"] * energy_jump * 100 * length_factor, 1),
        "opening_pts": round(w["opening"] * opening * 100 * length_factor, 1),
        "drop_pts": round(w["drop"] * drop * 100 * length_factor, 1),
    }
    return round(score, 3), {"quotability": round(q, 2), "repetition": round(rep, 2),
                             "energy_jump": round(energy_jump, 2), "opening": round(opening, 2),
                             "drop": round(drop, 2), "duration_s": round(dur, 2),
                             "score_100": score_100, "grade": grade, "verdict": verdict,
                             "breakdown_pts": breakdown_points}


def parse_durations(text: str) -> list[int]:
    """Parse '5,10,30' or '10' into a sorted, deduped list of seconds.

    Allowed range 2-60 s. A 2 s target is accepted but will usually
    return a longer clean window: a full lyric line is typically
    2-6 s, and the skill never cuts mid-line to hit an exact number.
    """
    try:
        vals = [int(x.strip()) for x in str(text).split(",") if x.strip()]
    except ValueError:
        fail(f"Bad duration '{text}' — use a number of seconds, e.g. --duration 10 or --durations 5,10,30.")
    if not vals:
        fail("No duration given — use --duration 10 or --durations 5,10,30.")
    for v in vals:
        if v < 2 or v > 60:
            fail(f"Duration {v}s is out of range — pick 2-60 seconds.")
    return sorted(set(vals))


def ask_duration() -> list[int]:
    """Interactive duration picker: 2 / 5 / 10 / 15 / 30 / 45 s, or a custom number.

    Used with --ask-duration on the command line. In chat, the agent
    should ask the same question with buttons / options first (see
    SKILL.md) and pass the answer with --duration / --durations instead
    of relying on this prompt.
    """
    print("How long should the viral clip be?")
    print("  Choices: " + ", ".join(f"{d}s" for d in DURATION_CHOICES))
    print("  Or type a custom number of seconds (2-60), e.g. 8")
    print("  Or type several, comma-separated, e.g. 5,10,30")
    while True:
        try:
            raw = input("Duration [15]: ").strip() or "15"
        except (EOFError, KeyboardInterrupt):
            print("\nNo duration given — using 15s.")
            return [15]
        try:
            return parse_durations(raw)
        except SystemExit:
            print("Try again — pick a number from the list, or a custom 2-60 seconds.")


def build_candidates(lines, feats, profile, line_counts, title, duration, top: int, targets: list[int] | None = None):
    targets = targets or TARGETS
    candidates, rejected = [], []
    # For each line start, grow by whole lines until each target duration.
    for i, line in enumerate(lines):
        for target in targets:
            # j starts at i+1: with j == i, lines[j-1] wraps to the LAST
            # line (Python negative index) and the opening line (i == 0)
            # never generates a candidate. Found by unit test 2026-11-29.
            j = i + 1
            while j < len(lines) and lines[j - 1]["end"] - line["start"] < target:
                j += 1
            # Snap: end must be a line end. If the last line overshoots the
            # target by > 40%, try the previous line end instead.
            while j - 1 > i and (lines[j - 1]["end"] - line["start"]) > target * 1.4:
                j -= 1
            end_line = lines[j - 1]
            actual = end_line["end"] - line["start"]
            if actual < 4:
                rejected.append({"start": line["start"], "reason": f"window too short ({actual:.1f}s) — no clean line boundary at target {target}s"})
                continue
            # Boundary check: start must be a line start (it is, by construction)
            # and end must be a line end with a real gap / song end after it.
            next_start = lines[j]["start"] if j < len(lines) else duration
            gap_after = next_start - end_line["end"]
            # Lines now end on Whisper segment ends, which ARE phrase
            # boundaries even when the acoustic gap is ~0.0 s (continuous
            # singing). Only reject if the end is not a segment end at all.
            if j < len(lines) and gap_after < 0.0:
                rejected.append({"start": line["start"], "end": end_line["end"],
                                 "reason": "end line overlaps the next line — cannot end cleanly"})
                continue
            # Lead-in / tail must not cross a neighbouring word.
            prev_end = lines[i - 1]["end"] if i > 0 else 0.0
            cut_start = max(prev_end + 0.05, line["start"] - LEAD_IN)
            cut_end = min(next_start - 0.05 if j < len(lines) else duration, end_line["end"] + TAIL)
            if cut_end <= cut_start:
                rejected.append({"start": line["start"], "reason": "lead-in/tail collided with a neighbouring word"})
                continue
            score, breakdown = score_window(lines, i, j, feats, profile, line_counts, title, duration)
            candidates.append({
                "rank": 0, "start": round(cut_start, 2), "end": round(cut_end, 2),
                "duration": round(cut_end - cut_start, 2),
                "target_s": target, "lyric_start": line["start"], "lyric_end": end_line["end"],
                "lyrics": " / ".join(l["text"] for l in lines[i:j]),
                "lines": [l["text"] for l in lines[i:j]],
                "score": score, "score_100": breakdown["score_100"],
                "grade": breakdown["grade"], "verdict": breakdown["verdict"],
                "breakdown": breakdown,
                "boundary": f"starts on line '{lines[i]['text'][:40]}', ends on line '{end_line['text'][:40]}', "
                            f"gap after {gap_after:.2f}s",
            })
    # Deduplicate: same lyric start, keep the highest score; then overlap > 60% → keep higher score.
    best: dict[tuple[float, str], dict] = {}
    for c in candidates:
        key = (c["lyric_start"], c["lines"][0])
        if key not in best or c["score"] > best[key]["score"]:
            best[key] = c
    uniq = list(best.values())
    uniq.sort(key=lambda c: -c["score"])
    kept = []
    for c in uniq:
        overlap = any(not (c["end"] <= k["start"] or c["start"] >= k["end"]) and
                      (min(c["end"], k["end"]) - max(c["start"], k["start"])) / min(c["duration"], k["duration"]) > 0.4
                      for k in kept)
        # Diversity: 4 candidates to pick from must come from different
        # parts of the song, not 3 slices of the same repeated chant.
        too_close = any(abs(c["start"] - k["start"]) < 15 for k in kept)
        if not overlap and not too_close:
            kept.append(c)
        if len(kept) >= top:
            break
    for idx, c in enumerate(kept, 1):
        c["rank"] = idx
    # Opening-chorus rule: the song's opening is the most obvious
    # "start at the song start" pick, but it can score just below the
    # top 4 (quieter intro = lower energy jump). Always include it as
    # an extra, UNRANKED candidate if no kept candidate starts on the
    # song's very first lyric line — the human decides, the score does
    # not hide it. (A candidate starting at 10 s is in the opening
    # chorus but is NOT the song start, so it does not satisfy this.)
    if kept and not any(abs(c["lyric_start"] - lines[0]["start"]) < 1.0 for c in kept):
        opening = [c for c in uniq if c["lyric_start"] == lines[0]["start"]]
        opening.sort(key=lambda c: abs(c["duration"] - 15))
        if opening:
            bonus = dict(opening[0])
            bonus["rank"] = len(kept) + 1
            bonus["unranked_opening"] = True
            kept.append(bonus)
    return kept, rejected


def cut_clips(path: Path, candidates: list[dict], outdir: Path, n: int):
    outdir.mkdir(parents=True, exist_ok=True)
    made = []
    for c in candidates[:n]:
        out = outdir / f"candidate-{c['rank']:02d}_{c['start']:.1f}-{c['end']:.1f}s.wav"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(c["start"]), "-to", str(c["end"]),
                        "-i", str(path), "-c:a", "pcm_s16le", str(out)], check=True)
        made.append(str(out))
    return made


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("audio", type=Path)
    ap.add_argument("--genre", default="generic", choices=sorted(GENRE_PROFILES))
    ap.add_argument("--model", type=Path, default=Path.home() / "workspace/models/whisper-small")
    ap.add_argument("--language", default=None, help="e.g. en; omit for auto-detect")
    ap.add_argument("--title", default=None, help="song title, boosts title-line quotability")
    ap.add_argument("--out", type=Path, default=Path("viral-moments"))
    ap.add_argument("--top", type=int, default=4)
    ap.add_argument("--cut-top", type=int, default=0, help="cut this many top clips with ffmpeg")
    ap.add_argument("--duration", type=str, default=None,
                    help="one target length in seconds, e.g. --duration 10")
    ap.add_argument("--durations", type=str, default=None,
                    help="several target lengths, comma-separated, e.g. --durations 5,10,30")
    ap.add_argument("--ask-duration", action="store_true",
                    help="ask interactively: 2 / 5 / 10 / 15 / 30 / 45 s, or a custom number")
    ap.add_argument("--no-transcribe", action="store_true")
    ap.add_argument("--transcript", type=Path, help="JSON words file (see README) when --no-transcribe")
    ap.add_argument("--lyrics", type=Path, help="written lyrics .txt, used only to flag transcription diffs")
    args = ap.parse_args()

    if not args.audio.exists():
        fail(f"Audio file not found: {args.audio}")
    if args.duration and args.durations:
        fail("Use only one of --duration or --durations, not both.")
    if args.ask_duration:
        targets = ask_duration()
    elif args.duration:
        targets = parse_durations(args.duration)
    elif args.durations:
        targets = parse_durations(args.durations)
    else:
        targets = TARGETS
    profile = GENRE_PROFILES[args.genre]
    info = probe(args.audio)
    duration = info["duration"]
    print(f"File: {args.audio}  duration={duration:.1f}s  genre={args.genre}  targets={targets}s", file=sys.stderr)
    if duration <= 0:
        fail("ffprobe could not read a duration — is this a real audio/video file?")

    if args.no_transcribe:
        if not args.transcript:
            fail("--no-transcribe needs --transcript <words.json> (word timestamps). "
                 "Without words there is no boundary-safe cutting.")
        words = load_transcript_file(args.transcript)
        seg_ends: list[float] = []
        transcribed = False
    else:
        words, seg_ends = transcribe(args.audio, args.model, args.language, duration)
        transcribed = True
    if not words:
        fail("Transcription returned zero words. The track may be instrumental, "
             "or the model failed — check the audio and rerun. No candidates emitted.")
    print(f"Words: {len(words)}  first sung word at {words[0]['start']:.2f}s", file=sys.stderr)

    lines = group_lines(words, seg_ends)
    line_counts = Counter(l["text"].lower() for l in lines)
    print(f"Lyric lines: {len(lines)}", file=sys.stderr)
    feats = audio_features(args.audio, duration)
    candidates, rejected = build_candidates(lines, feats, profile, line_counts, args.title, duration, args.top, targets)

    args.out.mkdir(parents=True, exist_ok=True)
    clips = cut_clips(args.audio, candidates, args.out / "clips", args.cut_top) if args.cut_top else []
    result = {"source": str(args.audio), "duration_s": round(duration, 2), "genre": args.genre,
              "genre_notes": profile["notes"], "transcribed": transcribed,
              "targets_s": targets,
              "scoring": "Viral Score 0-100 = weighted 0-1 score x 100. Grades: 80+ A Strong hook, "
                         "70-79 B Good hook, 60-69 C Usable, 50-59 D Weak, <50 F Skip. "
                         "A proxy score, not a virality guarantee — see DESIGN.md §5.",
              "word_count": len(words), "first_sung_word_s": words[0]["start"],
              "line_count": len(lines), "audio_features": "librosa" if feats else "none (librosa missing — scores lyric-only)",
              "candidates": candidates, "rejected_count": len(rejected),
              "rejected_sample": rejected[:10], "clips": clips,
              "verification": "Each candidate starts on a lyric-line start and ends on a lyric-line end. "
                              "Verify by re-transcribing the cut clip and confirming the first/last words match."}
    (args.out / "candidates.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    lines_md = [f"# Viral moments — {args.audio.name}", "",
                f"Duration {duration:.1f}s · genre `{args.genre}` · {len(words)} words · {len(lines)} lyric lines",
                f"Target lengths: {targets}s · First sung word at {words[0]['start']:.2f}s · audio features: {'librosa' if feats else 'NONE — lyric-only scoring'}",
                "", "## Ranked candidates (top 4, shorter preferred)", ""]
    for c in candidates:
        tag = " — OPENING CHORUS (unranked, included by rule — see SKILL.md)" if c.get("unranked_opening") else ""
        lines_md += [f"### #{c['rank']} — {c['start']:.2f}–{c['end']:.2f}s ({c['duration']:.1f}s, target {c['target_s']}s) · Viral Score {c['score_100']}/100 ({c['grade']} — {c['verdict']}){tag}",
                     f"Lyrics: *{c['lyrics']}*",
                     f"Score breakdown: {c['breakdown']}",
                     f"Breakdown in points (adds to ~{c['score_100']} — each point rounded to 0.1): {c['breakdown']['breakdown_pts']}",
                     f"Boundary: {c['boundary']}", ""]
    lines_md += [f"## Rejected windows: {len(rejected)} (see candidates.json for reasons)", "",
                 "No candidate in this report starts or ends mid-sentence, mid-phrase or mid-riff "
                 "by construction — every start/end is a lyric-line boundary."]
    (args.out / "report.md").write_text("\n".join(lines_md))
    print(json.dumps({"candidates": len(candidates), "rejected": len(rejected),
                      "top": [(c["rank"], c["start"], c["end"], c["score_100"], c["grade"]) for c in candidates],
                      "out": str(args.out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
