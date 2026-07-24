"""Transcribe Chinese audio to ZH + ID SRT with shared timestamps."""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

# Windows consoles are often cp1252; force UTF-8 so Chinese prints don't crash.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from deep_translator import GoogleTranslator
from faster_whisper import WhisperModel


def fmt_ts(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    ms = int(round(seconds * 1000))
    h, rem = divmod(ms, 3600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def clean_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


def write_srt(path: Path, cues: list[tuple[float, float, str]]) -> None:
    lines: list[str] = []
    for i, (start, end, text) in enumerate(cues, 1):
        lines.append(str(i))
        lines.append(f"{fmt_ts(start)} --> {fmt_ts(end)}")
        lines.append(text)
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8-sig")


def translate_batch(texts: list[str], src: str, dest: str) -> list[str]:
    translator = GoogleTranslator(source=src, target=dest)
    out: list[str] = []
    # Google free endpoint is happier with small batches
    batch_size = 20
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        try:
            translated = translator.translate_batch(chunk)
        except Exception:
            translated = [translator.translate(t) for t in chunk]
        for t, orig in zip(translated, chunk):
            out.append(clean_text(t) if t else orig)
        time.sleep(0.3)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stem", default="ep01")
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--compute-type", default="int8")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model {args.model} ({args.device}/{args.compute_type})...", flush=True)
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)

    print(f"Transcribing {args.audio} ...", flush=True)
    segments, info = model.transcribe(
        args.audio,
        language="zh",
        task="transcribe",
        beam_size=5,
        best_of=5,
        patience=1.0,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=300),
        word_timestamps=True,
        condition_on_previous_text=True,
        # Chinese dramas: prefer punctuation-friendly decoding
        temperature=0.0,
    )

    print(f"Detected language={info.language} p={info.language_probability:.3f}", flush=True)

    cues: list[tuple[float, float, str]] = []
    for seg in segments:
        text = clean_text(seg.text)
        if not text:
            continue
        start = float(seg.start)
        end = float(seg.end)
        # Tighten with word timestamps when available
        if seg.words:
            words = [w for w in seg.words if w.word and w.word.strip()]
            if words:
                start = float(words[0].start)
                end = float(words[-1].end)
        if end <= start:
            end = start + 0.4
        cues.append((start, end, text))
        print(f"  [{fmt_ts(start)} --> {fmt_ts(end)}] {text}", flush=True)

    if not cues:
        print("No speech segments found.", file=sys.stderr)
        return 1

    # Avoid overlapping cues (keep earlier end < later start)
    fixed: list[tuple[float, float, str]] = []
    for i, (start, end, text) in enumerate(cues):
        if i + 1 < len(cues):
            next_start = cues[i + 1][0]
            if end > next_start:
                end = max(start + 0.2, next_start - 0.02)
        fixed.append((start, end, text))
    cues = fixed

    zh_path = out_dir / f"{args.stem}.zh.srt"
    id_path = out_dir / f"{args.stem}.id.srt"
    write_srt(zh_path, cues)
    print(f"Wrote {zh_path}", flush=True)

    print("Translating to Indonesian...", flush=True)
    zh_texts = [t for _, _, t in cues]
    id_texts = translate_batch(zh_texts, src="zh-CN", dest="id")
    id_cues = [(s, e, t) for (s, e, _), t in zip(cues, id_texts)]
    write_srt(id_path, id_cues)
    print(f"Wrote {id_path}", flush=True)

    for (s, e, zh), (_, _, idn) in zip(cues, id_cues):
        print(f"  [{fmt_ts(s)} --> {fmt_ts(e)}]", flush=True)
        print(f"    ZH: {zh}", flush=True)
        print(f"    ID: {idn}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
