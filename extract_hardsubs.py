"""Extract burned-in hardsubs via OCR, then write source + translated SRT."""
from __future__ import annotations

import argparse
import atexit
import concurrent.futures as cf
import ctypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from difflib import SequenceMatcher
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from deep_translator import GoogleTranslator

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Cap BLAS/ONNX threads before workers spawn (process pool uses many procs).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("ORT_NUM_THREADS", "1")

ProgressCb = Callable[[str], None]
# (done_frames, total_frames, phase) e.g. ("OCR", "extract", "translate")
ProgressUpdateCb = Callable[[int, int, str], None]
# pause_event: set = running; clear = paused (wait). cancel_event: set = abort.
ControlEvents = tuple[threading.Event | None, threading.Event | None]

_LOG_PREFIX = ""
_tls = threading.local()


def _set_log_prefix(prefix: str) -> None:
    global _LOG_PREFIX
    _LOG_PREFIX = prefix
    _tls.prefix = prefix


def _current_prefix() -> str:
    return getattr(_tls, "prefix", None) or _LOG_PREFIX or ""


def _plog(msg: str) -> None:
    """Log with optional video prefix (thread-local for concurrent jobs)."""
    prefix = _current_prefix()
    if prefix:
        _log(f"[{prefix}] {msg}")
    else:
        _log(msg)

LANG_PRESETS: list[tuple[str, str, str]] = [
    ("auto", "Auto-detect", "auto"),
    ("zh", "Chinese", "zh-CN"),
    ("ja", "Japanese", "ja"),
    ("ko", "Korean", "ko"),
    ("en", "English", "en"),
    ("id", "Indonesian", "id"),
    ("vi", "Vietnamese", "vi"),
    ("th", "Thai", "th"),
    ("es", "Spanish", "es"),
    ("fr", "French", "fr"),
    ("de", "German", "de"),
    ("pt", "Portuguese", "pt"),
]

_FOLDER_ALIASES = {
    "zh-cn": "zh",
    "zh-tw": "zh",
    "zh": "zh",
    "chinese": "zh",
    "ja": "ja",
    "jp": "ja",
    "ko": "ko",
    "kr": "ko",
    "en": "en",
    "id": "id",
    "bahasa": "id",
    "vi": "vi",
    "th": "th",
    "es": "es",
    "fr": "fr",
    "de": "de",
    "pt": "pt",
    "auto": "auto",
}

_GOOGLE_SRC = {
    "zh": "zh-CN",
    "ja": "ja",
    "ko": "ko",
    "en": "en",
    "id": "id",
    "vi": "vi",
    "th": "th",
    "es": "es",
    "fr": "fr",
    "de": "de",
    "pt": "pt",
    "auto": "auto",
}


def folder_lang_code(code: str) -> str:
    raw = (code or "zh").strip().lower().replace("_", "-")
    return _FOLDER_ALIASES.get(raw, raw.split("-")[0] or "zh")


def google_lang_code(code: str, *, for_source: bool = True) -> str:
    folder = folder_lang_code(code)
    if folder == "auto":
        return "auto" if for_source else "id"
    return _GOOGLE_SRC.get(folder, folder)


def default_workers() -> int:
    return 4


def create_ocr():
    """Prefer new `rapidocr` (Python 3.12+); fall back to rapidocr-onnxruntime."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["ORT_NUM_THREADS"] = "1"
    try:
        from rapidocr import RapidOCR

        try:
            return RapidOCR(params={"EngineConfig.onnxruntime.intra_op_num_threads": 1})
        except TypeError:
            return RapidOCR()
        except Exception:
            return RapidOCR()
    except ImportError:
        from rapidocr_onnxruntime import RapidOCR

        return RapidOCR()


def iter_ocr_lines(raw):
    """Normalize RapidOCR output across package versions."""
    if hasattr(raw, "txts"):
        txts = raw.txts or ()
        scores = raw.scores or ()
        for text, conf in zip(txts, scores):
            yield str(text), float(conf)
        return

    result = raw[0] if isinstance(raw, tuple) else raw
    if not result:
        return
    for item in result:
        if isinstance(item, (list, tuple)) and len(item) >= 3:
            yield str(item[1]), float(item[2])


def win_short_path(path: Path) -> str | None:
    if os.name != "nt":
        return None
    try:
        abs_path = str(path.resolve())
        GetShortPathNameW = ctypes.windll.kernel32.GetShortPathNameW
        buf = ctypes.create_unicode_buffer(4096)
        n = GetShortPathNameW(abs_path, buf, 4096)
        if n and buf.value:
            return buf.value
    except Exception:
        return None
    return None


def ffmpeg_safe_path(path: Path, work_dir: Path) -> str:
    path = path.resolve()
    try:
        str(path).encode("ascii")
        return str(path)
    except UnicodeEncodeError:
        pass

    short = win_short_path(path)
    if short:
        try:
            short.encode("ascii")
            return short
        except UnicodeEncodeError:
            pass

    work_dir.mkdir(parents=True, exist_ok=True)
    dest = work_dir / f"input{path.suffix.lower() or '.mp4'}"
    if not dest.exists() or dest.stat().st_size != path.stat().st_size:
        _log("Copying video to temp (Unicode path)…")
        shutil.copy2(path, dest)
    return str(dest)


def imread_unicode(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


_FFMPEG: str | None = None
_FFPROBE: str | None = None
_LOG: ProgressCb | None = None

# Live OCR process pools — must be killed on app exit or they keep burning CPU.
_active_pools: set[cf.ProcessPoolExecutor] = set()
_pools_lock = threading.Lock()


def _register_pool(ex: cf.ProcessPoolExecutor) -> None:
    with _pools_lock:
        _active_pools.add(ex)


def _unregister_pool(ex: cf.ProcessPoolExecutor) -> None:
    with _pools_lock:
        _active_pools.discard(ex)


def _force_stop_executor(ex: cf.ProcessPoolExecutor) -> None:
    """Terminate worker processes immediately (do not leave orphans)."""
    procs = dict(getattr(ex, "_processes", {}) or {})
    for p in procs.values():
        try:
            if p.is_alive():
                p.terminate()
        except Exception:
            pass
    try:
        ex.shutdown(wait=False, cancel_futures=True)
    except TypeError:
        try:
            ex.shutdown(wait=False)
        except Exception:
            pass
    except Exception:
        pass
    for p in procs.values():
        try:
            if p.is_alive():
                p.kill()
        except Exception:
            pass
    _unregister_pool(ex)


def kill_all_ocr_workers() -> None:
    """Kill every OCR process-pool worker. Call on Cancel / window close."""
    with _pools_lock:
        pools = list(_active_pools)
    for ex in pools:
        _force_stop_executor(ex)
    try:
        import multiprocessing as mp

        for child in mp.active_children():
            try:
                child.terminate()
            except Exception:
                pass
        time.sleep(0.15)
        for child in mp.active_children():
            try:
                child.kill()
            except Exception:
                pass
    except Exception:
        pass


atexit.register(kill_all_ocr_workers)


def _log(msg: str) -> None:
    if _LOG:
        _LOG(msg)
    else:
        print(msg, flush=True)


def _candidate_ff_dirs() -> list[Path]:
    dirs: list[Path] = []
    here = Path(__file__).resolve().parent
    dirs.append(here / "bin")
    dirs.append(here / "ffmpeg" / "bin")
    local = os.environ.get("LOCALAPPDATA", "")
    if local:
        winget = Path(local) / "Microsoft" / "WinGet" / "Packages"
        if winget.is_dir():
            dirs.extend(winget.glob("Gyan.FFmpeg*/ffmpeg-*/bin"))
    for env_key in ("FFMPEG_PATH", "FFMPEG_HOME"):
        v = os.environ.get(env_key)
        if v:
            p = Path(v)
            dirs.append(p if p.is_dir() else p.parent)
    for extra in (
        r"C:\ffmpeg\bin",
        r"C:\Program Files\ffmpeg\bin",
        r"C:\ProgramData\chocolatey\bin",
    ):
        dirs.append(Path(extra))
    return dirs


def find_ff_tool(name: str) -> str:
    from shutil import which

    exe = f"{name}.exe" if os.name == "nt" else name
    found = which(name) or which(exe)
    if found:
        return found
    for d in _candidate_ff_dirs():
        cand = d / exe
        if cand.is_file():
            return str(cand)
    raise RuntimeError(
        f"{name} not found. Install FFmpeg and add it to PATH, "
        f"or put {exe} in:\n  {Path(__file__).resolve().parent / 'bin'}\n"
        f"Download: https://www.gyan.dev/ffmpeg/builds/ (ffmpeg-release-essentials.zip)"
    )


def get_ffmpeg() -> str:
    global _FFMPEG
    if not _FFMPEG:
        _FFMPEG = find_ff_tool("ffmpeg")
    return _FFMPEG


def get_ffprobe() -> str:
    global _FFPROBE
    if not _FFPROBE:
        _FFPROBE = find_ff_tool("ffprobe")
    return _FFPROBE


def run_ff(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    if cmd and cmd[0] in ("ffmpeg", "ffprobe"):
        cmd = [get_ffmpeg() if cmd[0] == "ffmpeg" else get_ffprobe(), *cmd[1:]]
    kwargs: dict = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "check": False,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        r = subprocess.run(cmd, **kwargs)
    except FileNotFoundError as e:
        raise RuntimeError(
            "ffmpeg/ffprobe executable missing. Install FFmpeg and add to PATH "
            f"(or place in bin/). Original: {e}"
        ) from e
    if r.returncode != 0:
        err = (r.stderr or r.stdout or "").strip()
        raise RuntimeError(f"{Path(cmd[0]).name} failed ({r.returncode}): {err[:800]}")
    return r


def fmt_ts(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    ms = int(round(seconds * 1000))
    h, rem = divmod(ms, 3600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def clean_ocr_text(text: str, src_lang: str) -> str:
    text = text.strip()
    lang = folder_lang_code(src_lang)
    if lang in ("zh", "ja", "ko"):
        text = re.sub(r"\s+", "", text)
        text = re.sub(
            r"[^\u4e00-\u9fff\u3040-\u30ff\u3400-\u4dbf\uac00-\ud7af"
            r"\u3000-\u303f\uff00-\uffef0-9A-Za-z，。！？、…—《》·：；“”‘’（）]",
            "",
            text,
        )
        return text
    if lang == "th":
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[^\u0e00-\u0e7f0-9A-Za-z\s.,!?'\-]", "", text)
        return text.strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s.,!?'\-àáâãäåèéêëìíîïòóôõöùúûüýÿñçÀ-ÿ]", "", text, flags=re.UNICODE)
    return text.strip()


def _script_ok(text: str, src_lang: str) -> bool:
    if not text:
        return False
    lang = folder_lang_code(src_lang)
    if lang == "zh":
        cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        return cjk >= max(1, len(text) // 3)
    if lang == "ja":
        jp = sum(
            1
            for ch in text
            if ("\u3040" <= ch <= "\u30ff") or ("\u4e00" <= ch <= "\u9fff")
        )
        return jp >= max(1, len(text) // 4)
    if lang == "ko":
        hang = sum(1 for ch in text if "\uac00" <= ch <= "\ud7af")
        return hang >= max(1, len(text) // 4)
    if lang == "th":
        th = sum(1 for ch in text if "\u0e00" <= ch <= "\u0e7f")
        return th >= max(1, len(text) // 4)
    letters = sum(1 for ch in text if ch.isalpha())
    return letters >= max(1, len(text) // 4)


def detect_lang_from_texts(texts: list[str]) -> str:
    """Heuristic script detector from OCR samples (once per video)."""
    blob = "".join(texts)
    if not blob:
        return "zh"
    cjk = sum(1 for ch in blob if "\u4e00" <= ch <= "\u9fff")
    kana = sum(1 for ch in blob if "\u3040" <= ch <= "\u30ff")
    hang = sum(1 for ch in blob if "\uac00" <= ch <= "\ud7af")
    thai = sum(1 for ch in blob if "\u0e00" <= ch <= "\u0e7f")
    latin = sum(1 for ch in blob if ("A" <= ch <= "Z") or ("a" <= ch <= "z"))
    scores = {
        "ja": kana * 3 + cjk,
        "ko": hang * 3,
        "th": thai * 3,
        "zh": cjk,
        "en": latin,
    }
    best = max(scores, key=scores.get)
    if scores[best] < max(3, len(blob) // 20):
        return "zh"
    # Prefer ja when kana present
    if kana >= 3 and scores["ja"] >= scores["zh"]:
        return "ja"
    if hang >= 3:
        return "ko"
    if thai >= 3:
        return "th"
    if best == "en" and latin > cjk:
        return "en"
    if cjk >= latin:
        return "zh"
    return best if best != "en" else "en"


def similar(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def write_srt(path: Path, cues: list[tuple[float, float, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for i, (start, end, text) in enumerate(cues, 1):
        lines.append(str(i))
        lines.append(f"{fmt_ts(start)} --> {fmt_ts(end)}")
        lines.append(text)
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8-sig")


def translate_batch(texts: list[str], src: str, dest: str) -> list[str]:
    src_g = google_lang_code(src, for_source=True)
    dest_g = google_lang_code(dest, for_source=False)
    translator = GoogleTranslator(source=src_g, target=dest_g)
    out: list[str] = []
    for i in range(0, len(texts), 15):
        chunk = texts[i : i + 15]
        try:
            translated = translator.translate_batch(chunk)
        except Exception:
            translated = []
            for t in chunk:
                try:
                    translated.append(translator.translate(t))
                except Exception:
                    translated.append(t)
        for t, orig in zip(translated, chunk):
            out.append((t or orig).strip())
        time.sleep(0.25)
    return out


def probe_duration(video: Path, work_dir: Path) -> float:
    ff_path = ffmpeg_safe_path(video, work_dir)
    r = run_ff(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            ff_path,
        ]
    )
    return float(r.stdout.strip())


def extract_frames(video: Path, fps: float, out_dir: Path, work_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ff_path = ffmpeg_safe_path(video, work_dir)
    pattern = str(out_dir / "f_%06d.jpg")
    run_ff(
        [
            "ffmpeg",
            "-y",
            "-i",
            ff_path,
            "-vf",
            f"fps={fps}",
            "-q:v",
            "2",
            pattern,
        ]
    )


# --- Process-pool OCR workers -------------------------------------------------

_worker_ocr = None
_worker_y0 = 0.60
_worker_y1 = 0.78
_worker_src = "zh"


def _init_ocr_worker(y0: float, y1: float, src_lang: str) -> None:
    global _worker_ocr, _worker_y0, _worker_y1, _worker_src
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["ORT_NUM_THREADS"] = "1"
    _worker_y0 = y0
    _worker_y1 = y1
    _worker_src = src_lang
    _worker_ocr = create_ocr()


def ocr_subtitle_band(ocr, img, y0_ratio: float, y1_ratio: float, src_lang: str) -> tuple[str, float]:
    h, w = img.shape[:2]
    y0, y1 = int(h * y0_ratio), int(h * y1_ratio)
    x0, x1 = int(w * 0.04), int(w * 0.96)
    crop = img[y0:y1, x0:x1]
    raw = ocr(crop)
    scored: list[tuple[float, str]] = []
    for text, conf in iter_ocr_lines(raw):
        t = clean_ocr_text(text, src_lang)
        if not t:
            continue
        if not _script_ok(t, src_lang):
            continue
        scored.append((float(conf), t))
    if not scored:
        return "", 0.0
    scored.sort(key=lambda x: (-x[0], -len(x[1])))
    best_conf, best = scored[0]
    extras = [t for c, t in scored[1:] if c >= best_conf - 0.15 and similar(t, best) < 0.85]
    text = best if not extras else best + extras[0]
    return text, best_conf


def _ocr_one_frame(args: tuple[int, str, float]) -> tuple[int, float, str, float]:
    """Worker entry: (index, path, fps) -> (index, t, text, conf)."""
    idx, path_str, fps = args
    t = idx / fps
    img = imread_unicode(Path(path_str))
    if img is None:
        return idx, t, "", 0.0
    text, conf = ocr_subtitle_band(_worker_ocr, img, _worker_y0, _worker_y1, _worker_src)
    return idx, t, text, conf


def _wait_if_paused(pause_event: threading.Event | None, cancel_event: threading.Event | None) -> bool:
    """Return False if cancelled."""
    if cancel_event is not None and cancel_event.is_set():
        return False
    if pause_event is None:
        return True
    while not pause_event.is_set():
        if cancel_event is not None and cancel_event.is_set():
            return False
        time.sleep(0.2)
    return cancel_event is None or not cancel_event.is_set()


def _log_frame_results(batch_hits: list[tuple[float, str, float]]) -> None:
    """Log OCR hits/empties in timestamp order for one finished batch."""
    for t, text, conf in sorted(batch_hits, key=lambda x: x[0]):
        if text:
            _plog(f"{fmt_ts(t)}  {text}  ({conf:.2f})")
        else:
            _plog(f"{fmt_ts(t)}  (no subtitle)")


def _run_ocr_batches(
    frame_paths: list[Path],
    fps: float,
    y0: float,
    y1: float,
    src_lang: str,
    workers: int,
    batch_size: int,
    batch_timeout: float,
    pause_event: threading.Event | None,
    cancel_event: threading.Event | None,
    progress_update: ProgressUpdateCb | None = None,
) -> list[tuple[float, str, float]]:
    """OCR all frames; stalled batches deferred to end and retried once."""
    n = len(frame_paths)
    results: list[tuple[float, str, float] | None] = [None] * n
    deferred: list[int] = []

    def emit_progress() -> None:
        done_count = sum(1 for r in results if r is not None)
        pct = int(100 * done_count / max(1, n))
        _plog(f"OCR progress {pct}% ({done_count}/{n})")
        if progress_update:
            progress_update(done_count, n, "OCR")

    def process_index_list(index_list: list[int], *, is_retry: bool) -> None:
        nonlocal deferred
        remaining = list(index_list)
        while remaining:
            if not _wait_if_paused(pause_event, cancel_event):
                return
            batch_idx = remaining[:batch_size]
            remaining = remaining[batch_size:]
            w = max(1, min(workers, len(batch_idx)))
            payloads = [(i, str(frame_paths[i]), fps) for i in batch_idx]
            # Fresh pool per batch so a stuck worker cannot poison later batches
            ex = cf.ProcessPoolExecutor(
                max_workers=w,
                initializer=_init_ocr_worker,
                initargs=(y0, y1, src_lang),
            )
            _register_pool(ex)
            stalled: list[int] = []
            batch_hits: list[tuple[float, str, float]] = []
            try:
                futures = {ex.submit(_ocr_one_frame, p): p[0] for p in payloads}
                pending = set(futures.keys())
                deadline = time.monotonic() + batch_timeout
                while pending:
                    if not _wait_if_paused(pause_event, cancel_event):
                        for f in pending:
                            f.cancel()
                        stalled = [futures[f] for f in pending]
                        pending.clear()
                        break
                    timeout = max(0.05, deadline - time.monotonic())
                    done, pending = cf.wait(
                        pending, timeout=timeout, return_when=cf.FIRST_COMPLETED
                    )
                    if not done and pending:
                        for f in list(pending):
                            stalled.append(futures[f])
                            f.cancel()
                        pending.clear()
                        tag = "retry stall" if is_retry else "stall"
                        _plog(f"OCR {tag} — deferred {len(stalled)} frame(s)")
                        break
                    for f in done:
                        idx = futures[f]
                        try:
                            i, t, text, conf = f.result()
                            results[i] = (t, text, conf)
                            batch_hits.append((t, text, conf))
                        except Exception:
                            miss = (idx / fps, "", 0.0)
                            results[idx] = miss
                            batch_hits.append(miss)
            finally:
                if stalled or (cancel_event is not None and cancel_event.is_set()):
                    _force_stop_executor(ex)
                else:
                    try:
                        ex.shutdown(wait=True, cancel_futures=True)
                    except TypeError:
                        ex.shutdown(wait=True)
                    except Exception:
                        _force_stop_executor(ex)
                    else:
                        _unregister_pool(ex)

            _log_frame_results(batch_hits)

            if stalled:
                if is_retry:
                    for i in stalled:
                        if results[i] is None:
                            results[i] = (i / fps, "", 0.0)
                else:
                    deferred.extend(stalled)
            if cancel_event is not None and cancel_event.is_set():
                return
            emit_progress()

    process_index_list(list(range(n)), is_retry=False)
    if cancel_event is not None and cancel_event.is_set():
        return [r if r is not None else (i / fps, "", 0.0) for i, r in enumerate(results)]

    retry_flat = [i for i in deferred if results[i] is None]
    if retry_flat:
        _plog(f"Retrying {len(retry_flat)} deferred frame(s)…")
        process_index_list(retry_flat, is_retry=True)
        for i in retry_flat:
            if results[i] is None:
                results[i] = (i / fps, "", 0.0)

    return [r if r is not None else (i / fps, "", 0.0) for i, r in enumerate(results)]


def merge_observations(
    observations: list[tuple[float, str, float]],
    min_conf: float,
    gap_merge: float,
    sim_thresh: float,
) -> list[tuple[float, float, str]]:
    cues: list[tuple[float, float, str]] = []
    cur_start = None
    cur_end = None
    cur_text = ""
    cur_votes: dict[str, int] = {}

    def flush() -> None:
        nonlocal cur_start, cur_end, cur_text, cur_votes
        if cur_start is None or not cur_votes:
            cur_start = cur_end = None
            cur_text = ""
            cur_votes = {}
            return
        text = max(cur_votes.items(), key=lambda kv: (kv[1], len(kv[0])))[0]
        end = cur_end if cur_end is not None else cur_start
        if end - cur_start < 0.35:
            end = cur_start + 0.35
        cues.append((cur_start, end, text))
        cur_start = cur_end = None
        cur_text = ""
        cur_votes = {}

    for t, text, conf in observations:
        if not text or conf < min_conf:
            if cur_start is not None and cur_end is not None and t - cur_end > gap_merge:
                flush()
            continue

        if cur_start is None:
            cur_start = t
            cur_end = t
            cur_text = text
            cur_votes = {text: 1}
            continue

        same = similar(text, cur_text) >= sim_thresh or similar(
            text, max(cur_votes, key=cur_votes.get)
        ) >= sim_thresh
        if same and t - (cur_end or cur_start) <= gap_merge + 0.05:
            cur_end = t
            cur_votes[text] = cur_votes.get(text, 0) + 1
            cur_text = max(cur_votes.items(), key=lambda kv: (kv[1], len(kv[0])))[0]
        else:
            flush()
            cur_start = t
            cur_end = t
            cur_text = text
            cur_votes = {text: 1}

    flush()

    fixed: list[tuple[float, float, str]] = []
    for i, (s, e, text) in enumerate(cues):
        if i + 1 < len(cues):
            next_s = cues[i + 1][0]
            e2 = min(next_s - 0.04, max(e + 0.20, e))
            if e2 <= s:
                e2 = s + 0.2
            fixed.append((s, e2, text))
        else:
            fixed.append((s, e + 0.35, text))
    return fixed


def subtitle_paths(
    video: Path,
    stem: str,
    softsub_root: Path | None = None,
    *,
    src_lang: str = "zh",
    dest_lang: str = "id",
) -> tuple[Path, Path]:
    """Return (src_srt, dest_srt) under softsub/{src} and softsub/{dest}."""
    root = softsub_root or (video.parent / "softsub")
    src_code = folder_lang_code(src_lang)
    dest_code = folder_lang_code(dest_lang)
    if src_code == "auto":
        src_code = "zh"
    src_path = root / src_code / f"{stem}.srt"
    dest_path = root / dest_code / f"{stem}.srt"
    return src_path, dest_path


def _detect_src_lang(
    frame_paths: list[Path],
    fps: float,
    y0: float,
    y1: float,
    workers: int,
) -> str:
    """OCR a small sample and detect language once per video."""
    sample_n = min(60, len(frame_paths))
    if sample_n == 0:
        return "zh"
    step = max(1, len(frame_paths) // sample_n)
    sample_paths = [frame_paths[i] for i in range(0, len(frame_paths), step)][:sample_n]
    _plog(f"Detecting input language ({len(sample_paths)} sample frames)…")
    texts: list[str] = []
    ocr = create_ocr()
    for fp in sample_paths:
        img = imread_unicode(fp)
        if img is None:
            continue
        h, w = img.shape[:2]
        crop = img[int(h * y0) : int(h * y1), int(w * 0.04) : int(w * 0.96)]
        try:
            raw = ocr(crop)
        except Exception:
            continue
        for text, conf in iter_ocr_lines(raw):
            t = re.sub(r"\s+", "", str(text))
            if t and conf >= 0.35:
                texts.append(t)
        if len(texts) >= 25:
            break
    if not texts:
        _plog("Input language unclear — using zh")
        return "zh"
    lang = detect_lang_from_texts(texts)
    _plog(f"Detected input language: {lang}")
    return lang

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="Video file, or folder of .mp4 files")
    ap.add_argument(
        "--softsub-dir",
        help='Softsub root folder (default: "<video folder>/softsub")',
    )
    ap.add_argument("--stem", help="Output filename stem (default: video stem)")
    ap.add_argument("--fps", type=float, default=5.0, help="OCR sample rate")
    ap.add_argument("--y0", type=float, default=0.60)
    ap.add_argument("--y1", type=float, default=0.78)
    ap.add_argument("--min-conf", type=float, default=0.45)
    ap.add_argument("--workers", type=int, default=0, help="OCR worker processes (0=auto)")
    ap.add_argument("--src-lang", default="auto", help="OCR/source language or 'auto'")
    ap.add_argument("--dest-lang", default="id", help="Translation target language")
    args = ap.parse_args()

    workers = args.workers if args.workers > 0 else default_workers()
    softsub_root = Path(args.softsub_dir) if args.softsub_dir else None

    video_arg = Path(args.video).expanduser()
    if video_arg.is_dir():
        videos = sorted(
            [p for p in video_arg.iterdir() if p.suffix.lower() == ".mp4"],
            key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem,
        )
        if not videos:
            print(f"No .mp4 files in {video_arg}", file=sys.stderr)
            return 1
        rc = 0
        for video in videos:
            _log(f"=== {video.name} ===")
            code = process_video(
                video,
                softsub_root=softsub_root or (video.parent / "softsub"),
                stem=args.stem,
                fps=args.fps,
                y0=args.y0,
                y1=args.y1,
                min_conf=args.min_conf,
                workers=workers,
                src_lang=args.src_lang,
                dest_lang=args.dest_lang,
            )
            if code != 0:
                rc = code
        return rc

    return process_video(
        video_arg,
        softsub_root=softsub_root or (video_arg.parent / "softsub"),
        stem=args.stem,
        fps=args.fps,
        y0=args.y0,
        y1=args.y1,
        min_conf=args.min_conf,
        workers=workers,
        src_lang=args.src_lang,
        dest_lang=args.dest_lang,
    )


def process_video(
    video: Path,
    *,
    softsub_root: Path,
    stem: str | None,
    fps: float,
    y0: float,
    y1: float,
    min_conf: float,
    workers: int = 0,
    src_lang: str = "auto",
    dest_lang: str = "id",
    pause_event: threading.Event | None = None,
    cancel_event: threading.Event | None = None,
    progress_cb: ProgressCb | None = None,
    progress_update: ProgressUpdateCb | None = None,
) -> int:
    """OCR + translate (CLI / simple callers). GUI may split these for pipelining."""
    global _LOG
    prev_log = _LOG
    prev_prefix = _current_prefix()
    if progress_cb:
        _LOG = progress_cb

    try:
        result = ocr_video(
            video,
            softsub_root=softsub_root,
            stem=stem,
            fps=fps,
            y0=y0,
            y1=y1,
            min_conf=min_conf,
            workers=workers if workers > 0 else default_workers(),
            src_lang=src_lang,
            dest_lang=dest_lang,
            pause_event=pause_event,
            cancel_event=cancel_event,
            progress_update=progress_update,
        )
        if result.code != 0:
            return result.code
        return translate_ocr_result(
            result,
            pause_event=pause_event,
            cancel_event=cancel_event,
            progress_update=progress_update,
        )
    finally:
        _LOG = prev_log
        _set_log_prefix(prev_prefix)


@dataclass
class OcrJobResult:
    code: int
    cues: list[tuple[float, float, str]]
    src_path: Path | None
    dest_path: Path | None
    resolved_src: str
    dest_code: str
    video_name: str


def ocr_video(
    video: Path,
    *,
    softsub_root: Path,
    stem: str | None,
    fps: float,
    y0: float,
    y1: float,
    min_conf: float,
    workers: int,
    src_lang: str,
    dest_lang: str,
    pause_event: threading.Event | None = None,
    cancel_event: threading.Event | None = None,
    progress_cb: ProgressCb | None = None,
    progress_update: ProgressUpdateCb | None = None,
) -> OcrJobResult:
    """Extract frames, OCR, merge, write source SRT. Does not translate."""
    global _LOG
    prev_log = _LOG
    prev_prefix = _current_prefix()
    if progress_cb:
        _LOG = progress_cb

    empty = OcrJobResult(1, [], None, None, "zh", "id", "")
    try:
        video = Path(video).expanduser().resolve()
        if not video.is_file():
            _log(f"Video not found: {video}")
            return empty

        if cancel_event is not None and cancel_event.is_set():
            return OcrJobResult(2, [], None, None, "zh", "id", video.name)

        workers = workers if workers > 0 else default_workers()
        stem = stem or video.stem
        softsub_root = Path(softsub_root).expanduser()
        dest_code = folder_lang_code(dest_lang)
        _set_log_prefix(video.name)

        def phase(done: int, total: int, name: str) -> None:
            if progress_update:
                progress_update(done, total, name)

        with tempfile.TemporaryDirectory(prefix="hardsub_") as tmp:
            work_dir = Path(tmp) / "work"
            frame_dir = Path(tmp) / "frames"
            work_dir.mkdir(parents=True, exist_ok=True)

            duration = probe_duration(video, work_dir)
            _plog(f"{duration:.0f}s @ {fps} FPS, workers={workers}")
            phase(0, 100, "extract")

            if not _wait_if_paused(pause_event, cancel_event):
                return OcrJobResult(2, [], None, None, "zh", dest_code, video.name)

            _plog("Extracting frames…")
            extract_frames(video, fps, frame_dir, work_dir)
            frames = sorted(frame_dir.glob("f_*.jpg"))
            if not frames:
                _plog("No frames extracted.")
                return OcrJobResult(1, [], None, None, "zh", dest_code, video.name)
            phase(5, 100, "extract")

            if not _wait_if_paused(pause_event, cancel_event):
                return OcrJobResult(2, [], None, None, "zh", dest_code, video.name)

            resolved_src = folder_lang_code(src_lang)
            if resolved_src == "auto":
                _plog("Input language = auto — detecting…")
                resolved_src = _detect_src_lang(frames, fps, y0, y1, workers)
                _set_log_prefix(video.name)
            else:
                _plog(f"Input language = {resolved_src} (detection skipped)")

            src_path, dest_path = subtitle_paths(
                video, stem, softsub_root, src_lang=resolved_src, dest_lang=dest_code
            )
            src_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.parent.mkdir(parents=True, exist_ok=True)

            if not _wait_if_paused(pause_event, cancel_event):
                return OcrJobResult(2, [], None, None, resolved_src, dest_code, video.name)

            _plog(f"OCR on {len(frames)} frames…")
            observations = _run_ocr_batches(
                frames,
                fps=fps,
                y0=y0,
                y1=y1,
                src_lang=resolved_src,
                workers=workers,
                batch_size=max(8, workers * 2),
                batch_timeout=max(45.0, 2.5 * max(8, workers * 2)),
                pause_event=pause_event,
                cancel_event=cancel_event,
                progress_update=progress_update,
            )

            if cancel_event is not None and cancel_event.is_set():
                return OcrJobResult(2, [], None, None, resolved_src, dest_code, video.name)

        _plog("Merging…")
        phase(0, 1, "merge")
        cues = merge_observations(
            observations, min_conf=min_conf, gap_merge=0.45, sim_thresh=0.72
        )
        if not cues:
            _plog("No hardsubs detected.")
            return OcrJobResult(1, [], src_path, dest_path, resolved_src, dest_code, video.name)

        cues = [(s, min(e, duration), text) for s, e, text in cues]
        write_srt(src_path, cues)
        _plog(f"Wrote softsub/{folder_lang_code(resolved_src)}/{stem}.srt ({len(cues)} cues)")
        phase(1, 1, "merge")
        return OcrJobResult(0, cues, src_path, dest_path, resolved_src, dest_code, video.name)
    finally:
        _LOG = prev_log
        _set_log_prefix(prev_prefix)


def translate_ocr_result(
    result: OcrJobResult,
    *,
    pause_event: threading.Event | None = None,
    cancel_event: threading.Event | None = None,
    progress_cb: ProgressCb | None = None,
    progress_update: ProgressUpdateCb | None = None,
) -> int:
    """Translate cues and write destination SRT."""
    global _LOG
    if result.code != 0:
        return result.code
    if result.dest_path is None or not result.cues:
        return 1

    prev_log = _LOG
    prev_prefix = _current_prefix()
    if progress_cb:
        _LOG = progress_cb
    _set_log_prefix(result.video_name)

    try:
        if cancel_event is not None and cancel_event.is_set():
            return 2
        if not _wait_if_paused(pause_event, cancel_event):
            return 2

        if progress_update:
            progress_update(0, 1, "translate")
        _plog(f"Translating → {result.dest_code}…")
        dest_texts = translate_batch(
            [t for _, _, t in result.cues], src=result.resolved_src, dest=result.dest_code
        )
        if cancel_event is not None and cancel_event.is_set():
            return 2
        dest_cues = [(s, e, t) for (s, e, _), t in zip(result.cues, dest_texts)]
        write_srt(result.dest_path, dest_cues)
        _plog(f"Wrote softsub/{result.dest_code}/{result.dest_path.stem}.srt")
        if progress_update:
            progress_update(1, 1, "done")
        return 0
    finally:
        _LOG = prev_log
        _set_log_prefix(prev_prefix)


# Keep old name used internally — removed; process_video is the combined entry.


if __name__ == "__main__":
    # Required for Windows process pool
    raise SystemExit(main())
