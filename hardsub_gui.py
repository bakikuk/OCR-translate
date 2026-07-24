"""SoftSub GUI — hardsub OCR job queue with multi-select and persistence."""
from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
import tkinter as tk

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from extract_hardsubs import (
    LANG_PRESETS,
    default_workers,
    find_ff_tool,
    folder_lang_code,
    kill_all_ocr_workers,
    ocr_video,
    translate_ocr_result,
)

VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v"}
APP_DIR = Path(__file__).resolve().parent
QUEUE_STATE_PATH = APP_DIR / "queue_state.json"

STATUSES = ("queued", "running", "paused", "done", "failed", "cancelled")
# In-progress statuses shown in the Status column (and treated like "running")
ACTIVE_STATUSES = frozenset(
    {"running", "extracting", "ocr", "merging", "translating", "paused"}
)
BUSY_STATUSES = frozenset(
    {"running", "extracting", "ocr", "merging", "translating"}
)

# (label, y0, y1) — vertical band as fraction of frame height (0=top, 1=bottom)
SUBTITLE_POSITIONS: list[tuple[str, float, float]] = [
    ("Top", 0.05, 0.22),
    ("Upper (1/4)", 0.15, 0.35),
    ("Middle", 0.40, 0.60),
    ("Lower (3/4)", 0.65, 0.85),
    ("Bottom", 0.60, 0.78),
    ("Custom", 0.60, 0.78),
]


@dataclass
class Job:
    id: str
    path: str
    status: str = "queued"
    src_lang: str = "auto"
    dest_lang: str = "id"
    fps: float = 5.0
    workers: int = 0
    y0: float = 0.40
    y1: float = 0.60
    position: str = "Middle"
    error: str = ""
    progress: str = ""
    progress_pct: int = 0

    @staticmethod
    def new(
        path: Path,
        src: str,
        dest: str,
        fps: float,
        workers: int,
        y0: float,
        y1: float,
        position: str,
    ) -> "Job":
        return Job(
            id=uuid.uuid4().hex[:12],
            path=str(path.resolve()),
            src_lang=src,
            dest_lang=dest,
            fps=fps,
            workers=workers or default_workers(),
            y0=y0,
            y1=y1,
            position=position,
            progress="",
            progress_pct=0,
        )


def collect_videos(path: Path) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix.lower() in VIDEO_EXTS else []
    videos = [p for p in path.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
    videos.sort(key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem.lower())
    return videos


def check_ffmpeg() -> str:
    ff = find_ff_tool("ffmpeg")
    fp = find_ff_tool("ffprobe")
    return f"ffmpeg OK\nffprobe OK"


class SoftSubApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("SoftSub — Hardsub Extractor")
        self.geometry("900x640")
        self.minsize(720, 520)

        n_cpu = os.cpu_count() or 4
        self.fps_var = tk.StringVar(value="5")
        self.ocr_workers_var = tk.StringVar(value=str(default_workers()))
        self.video_workers_var = tk.StringVar(value="1")
        self.src_lang_var = tk.StringVar(value="Auto-detect")
        self.dest_lang_var = tk.StringVar(value="Indonesian")
        self.position_var = tk.StringVar(value="Middle")
        self.y0_var = tk.StringVar(value="0.40")
        self.y1_var = tk.StringVar(value="0.60")
        self.status_var = tk.StringVar(value="Ready")
        self._lang_label_to_code = {label: code for code, label, _ in LANG_PRESETS}
        self._lang_code_to_label = {code: label for code, label, _ in LANG_PRESETS}
        self._pos_map = {label: (y0, y1) for label, y0, y1 in SUBTITLE_POSITIONS}

        self.jobs: list[Job] = []
        self._selected_ids: set[str] = set()
        self._job_rows: dict[str, dict] = {}
        self._log_q: queue.Queue[str] = queue.Queue()
        self._cancel = threading.Event()
        # set = not paused (running allowed); clear = paused
        self._pause = threading.Event()
        self._pause.set()
        self._runner: threading.Thread | None = None
        self._persist_after: str | None = None
        self._log_lines = 0

        self._build()
        self._load_queue()
        self.after(100, self._drain_log)
        self.after(200, self._check_deps)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # --- UI -----------------------------------------------------------------

    def _build(self) -> None:
        pad = {"padx": 10, "pady": 4}
        frm = ttk.Frame(self, padding=10)
        frm.pack(fill=tk.BOTH, expand=True)

        # Settings
        opts = ttk.LabelFrame(frm, text="Settings", padding=8)
        opts.pack(fill=tk.X, **pad)

        row1 = ttk.Frame(opts)
        row1.pack(fill=tk.X, pady=2)
        ttk.Label(row1, text="OCR FPS").pack(side=tk.LEFT)
        ttk.Spinbox(row1, from_=1, to=15, width=5, textvariable=self.fps_var).pack(
            side=tk.LEFT, padx=(6, 16)
        )
        ttk.Label(row1, text="OCR workers").pack(side=tk.LEFT)
        ttk.Spinbox(
            row1, from_=1, to=max(64, os.cpu_count() or 4), width=5, textvariable=self.ocr_workers_var
        ).pack(side=tk.LEFT, padx=(6, 16))
        ttk.Label(row1, text="Concurrent videos").pack(side=tk.LEFT)
        ttk.Spinbox(row1, from_=1, to=8, width=5, textvariable=self.video_workers_var).pack(
            side=tk.LEFT, padx=(6, 8)
        )

        row2 = ttk.Frame(opts)
        row2.pack(fill=tk.X, pady=2)
        ttk.Label(row2, text="Input language").pack(side=tk.LEFT)
        src_vals = [label for _, label, _ in LANG_PRESETS]
        self.src_combo = ttk.Combobox(
            row2, textvariable=self.src_lang_var, values=src_vals, width=16, state="readonly"
        )
        self.src_combo.pack(side=tk.LEFT, padx=(6, 16))
        ttk.Label(row2, text="Output language").pack(side=tk.LEFT)
        dest_vals = [label for code, label, _ in LANG_PRESETS if code != "auto"]
        self.dest_combo = ttk.Combobox(
            row2, textvariable=self.dest_lang_var, values=dest_vals, width=16, state="readonly"
        )
        self.dest_combo.pack(side=tk.LEFT, padx=(6, 8))

        row3 = ttk.Frame(opts)
        row3.pack(fill=tk.X, pady=2)
        ttk.Label(row3, text="Subtitle position").pack(side=tk.LEFT)
        pos_vals = [label for label, _, _ in SUBTITLE_POSITIONS]
        self.pos_combo = ttk.Combobox(
            row3, textvariable=self.position_var, values=pos_vals, width=14, state="readonly"
        )
        self.pos_combo.pack(side=tk.LEFT, padx=(6, 12))
        self.pos_combo.bind("<<ComboboxSelected>>", self._on_position_change)
        ttk.Label(row3, text="y0").pack(side=tk.LEFT)
        self.y0_spin = ttk.Spinbox(
            row3, from_=0.0, to=0.95, increment=0.01, width=6, textvariable=self.y0_var
        )
        self.y0_spin.pack(side=tk.LEFT, padx=(4, 8))
        ttk.Label(row3, text="y1").pack(side=tk.LEFT)
        self.y1_spin = ttk.Spinbox(
            row3, from_=0.05, to=1.0, increment=0.01, width=6, textvariable=self.y1_var
        )
        self.y1_spin.pack(side=tk.LEFT, padx=(4, 8))
        ttk.Label(
            row3,
            text="(0=top … 1=bottom; 1/4≈Upper, 3/4≈Lower, or Custom)",
            foreground="#555",
        ).pack(side=tk.LEFT, padx=(4, 0))
        self._on_position_change()

        ttk.Label(
            opts,
            text="Load ≈ concurrent videos × OCR workers. Output: <video folder>/softsub/{src}/ and softsub/{dest}/",
            foreground="#555",
        ).pack(anchor=tk.W, pady=(4, 0))

        # Queue
        qfrm = ttk.LabelFrame(frm, text="Job queue", padding=8)
        qfrm.pack(fill=tk.BOTH, expand=True, **pad)

        add_row = ttk.Frame(qfrm)
        add_row.pack(fill=tk.X, pady=(0, 4))
        ttk.Button(add_row, text="Add files…", command=self._add_files).pack(side=tk.LEFT)
        ttk.Button(add_row, text="Add folder…", command=self._add_folder).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(add_row, text="Remove", command=self._remove_selected).pack(side=tk.LEFT, padx=(16, 0))
        ttk.Button(add_row, text="Clear done", command=self._clear_done).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(add_row, text="Clear all", command=self._clear_all).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(add_row, text="Move up", command=lambda: self._move_selected(-1)).pack(
            side=tk.LEFT, padx=(16, 0)
        )
        ttk.Button(add_row, text="Move down", command=lambda: self._move_selected(1)).pack(
            side=tk.LEFT, padx=(6, 0)
        )
        ttk.Button(add_row, text="Re-queue", command=self._requeue_selected).pack(side=tk.LEFT, padx=(16, 0))
        ttk.Button(add_row, text="Apply settings", command=self._apply_langs_selected).pack(
            side=tk.LEFT, padx=(6, 0)
        )

        # Queue header
        hdr = ttk.Frame(qfrm)
        hdr.pack(fill=tk.X, pady=(0, 2))
        ttk.Label(hdr, text="Status", width=10).pack(side=tk.LEFT)
        ttk.Label(hdr, text="%", width=5).pack(side=tk.LEFT)
        ttk.Label(hdr, text="Progress", width=18).pack(side=tk.LEFT, padx=(4, 0))
        ttk.Label(hdr, text="File").pack(side=tk.LEFT, padx=(8, 0))

        list_wrap = ttk.Frame(qfrm)
        list_wrap.pack(fill=tk.BOTH, expand=True)
        self.queue_canvas = tk.Canvas(list_wrap, highlightthickness=0, height=220)
        scroll = ttk.Scrollbar(list_wrap, orient=tk.VERTICAL, command=self.queue_canvas.yview)
        self.queue_inner = ttk.Frame(self.queue_canvas)
        self.queue_inner.bind(
            "<Configure>",
            lambda e: self.queue_canvas.configure(scrollregion=self.queue_canvas.bbox("all")),
        )
        self._queue_window = self.queue_canvas.create_window((0, 0), window=self.queue_inner, anchor="nw")
        self.queue_canvas.configure(yscrollcommand=scroll.set)
        self.queue_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.queue_canvas.bind(
            "<Configure>",
            lambda e: self.queue_canvas.itemconfigure(self._queue_window, width=e.width),
        )
        self.queue_canvas.bind_all("<MouseWheel>", self._on_queue_mousewheel)

        # Controls
        btn_row = ttk.Frame(frm)
        btn_row.pack(fill=tk.X, **pad)
        self.start_btn = ttk.Button(btn_row, text="Start", command=self._start)
        self.start_btn.pack(side=tk.LEFT)
        self.pause_btn = ttk.Button(
            btn_row, text="Pause", command=self._pause_run, state=tk.DISABLED
        )
        self.pause_btn.pack(side=tk.LEFT, padx=(6, 0))
        self.resume_btn = ttk.Button(
            btn_row, text="Resume", command=self._resume_run, state=tk.DISABLED
        )
        self.resume_btn.pack(side=tk.LEFT, padx=(6, 0))
        self.cancel_btn = ttk.Button(
            btn_row, text="Cancel", command=self._request_cancel, state=tk.DISABLED
        )
        self.cancel_btn.pack(side=tk.LEFT, padx=(6, 0))

        self.progress = ttk.Progressbar(frm, mode="determinate")
        self.progress.pack(fill=tk.X, **pad)
        ttk.Label(frm, textvariable=self.status_var).pack(anchor=tk.W, padx=10)

        log_frm = ttk.LabelFrame(frm, text="Log", padding=6)
        log_frm.pack(fill=tk.BOTH, expand=True, **pad)
        self.log = tk.Text(log_frm, height=10, wrap=tk.WORD, font=("Consolas", 9))
        log_scroll = ttk.Scrollbar(log_frm, command=self.log.yview)
        self.log.configure(yscrollcommand=log_scroll.set)
        self.log.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        log_scroll.pack(side=tk.RIGHT, fill=tk.Y)

    def _src_code(self) -> str:
        return self._lang_label_to_code.get(self.src_lang_var.get(), "auto")

    def _dest_code(self) -> str:
        return self._lang_label_to_code.get(self.dest_lang_var.get(), "id")

    def _on_position_change(self, _evt=None) -> None:
        label = self.position_var.get()
        if label != "Custom" and label in self._pos_map:
            y0, y1 = self._pos_map[label]
            self.y0_var.set(f"{y0:.2f}")
            self.y1_var.set(f"{y1:.2f}")
            state = tk.DISABLED
        else:
            state = tk.NORMAL
        self.y0_spin.configure(state=state)
        self.y1_spin.configure(state=state)

    def _read_band(self) -> tuple[str, float, float] | None:
        pos = self.position_var.get() or "Middle"
        try:
            y0 = float(self.y0_var.get())
            y1 = float(self.y1_var.get())
        except ValueError:
            messagebox.showerror("SoftSub", "y0 / y1 must be numbers between 0 and 1.")
            return None
        if not (0.0 <= y0 < y1 <= 1.0):
            messagebox.showerror("SoftSub", "Need 0 ≤ y0 < y1 ≤ 1 (y0=top, y1=bottom of OCR band).")
            return None
        if pos != "Custom" and pos in self._pos_map:
            y0, y1 = self._pos_map[pos]
        return pos, y0, y1

    def _read_settings(self) -> tuple[float, int, int, str, float, float] | None:
        try:
            fps = float(self.fps_var.get())
            ocr_w = int(self.ocr_workers_var.get())
            vid_w = int(self.video_workers_var.get())
            if fps <= 0 or ocr_w < 1 or vid_w < 1:
                raise ValueError
        except ValueError:
            messagebox.showerror("SoftSub", "FPS / workers must be positive numbers.")
            return None
        band = self._read_band()
        if band is None:
            return None
        pos, y0, y1 = band
        return fps, ocr_w, vid_w, pos, y0, y1

    # --- Queue persistence --------------------------------------------------

    def _schedule_persist(self) -> None:
        if self._persist_after:
            self.after_cancel(self._persist_after)
        self._persist_after = self.after(300, self._save_queue)

    def _save_queue(self) -> None:
        self._persist_after = None
        data = {
            "settings": {
                "fps": self.fps_var.get(),
                "ocr_workers": self.ocr_workers_var.get(),
                "video_workers": self.video_workers_var.get(),
                "src_lang": self.src_lang_var.get(),
                "dest_lang": self.dest_lang_var.get(),
                "position": self.position_var.get(),
                "y0": self.y0_var.get(),
                "y1": self.y1_var.get(),
            },
            "jobs": [asdict(j) for j in self.jobs],
        }
        try:
            QUEUE_STATE_PATH.write_text(
                json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        except OSError as e:
            self._log_q.put(f"Could not save queue: {e}")

    def _load_queue(self) -> None:
        if not QUEUE_STATE_PATH.is_file():
            return
        try:
            data = json.loads(QUEUE_STATE_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        settings = data.get("settings") or {}
        if "fps" in settings:
            self.fps_var.set(str(settings["fps"]))
        if "ocr_workers" in settings:
            self.ocr_workers_var.set(str(settings["ocr_workers"]))
        if "video_workers" in settings:
            self.video_workers_var.set(str(settings["video_workers"]))
        if "src_lang" in settings:
            self.src_lang_var.set(settings["src_lang"])
        if "dest_lang" in settings:
            self.dest_lang_var.set(settings["dest_lang"])
        if "position" in settings:
            self.position_var.set(settings["position"])
        if "y0" in settings:
            self.y0_var.set(str(settings["y0"]))
        if "y1" in settings:
            self.y1_var.set(str(settings["y1"]))
        self._on_position_change()

        restored = 0
        for raw in data.get("jobs") or []:
            try:
                job = Job(**{k: raw[k] for k in Job.__dataclass_fields__ if k in raw})
            except TypeError:
                continue
            if job.status in ACTIVE_STATUSES:
                job.status = "queued"
                job.error = ""
                job.progress = ""
                job.progress_pct = 0
            self.jobs.append(job)
            restored += 1
        self._refresh_tree()
        if restored:
            self._append_log(f"Restored {restored} job(s) from previous session.")
            incomplete = sum(1 for j in self.jobs if j.status in ("queued", "failed"))
            if incomplete:
                self.status_var.set(f"Restored queue — {incomplete} incomplete. Press Start to continue.")

    def _on_close(self) -> None:
        if self._runner and self._runner.is_alive():
            if not messagebox.askyesno(
                "SoftSub",
                "Jobs are still running. Exit anyway?\n"
                "OCR worker processes will be stopped.\n"
                "(Queue will be saved; unfinished jobs restart next time.)",
            ):
                return
            self._cancel.set()
            self._pause.set()
        # Always kill OCR pools — otherwise CPU stays pegged after the window closes
        try:
            kill_all_ocr_workers()
        except Exception:
            pass
        self._save_queue()
        self.destroy()

    # --- Queue UI ops -------------------------------------------------------

    def _on_queue_mousewheel(self, event) -> None:
        # Only scroll when pointer is over the queue canvas
        try:
            widget = self.winfo_containing(event.x_root, event.y_root)
        except Exception:
            return
        if widget is None:
            return
        w = widget
        while w is not None:
            if w == self.queue_canvas or w == self.queue_inner:
                self.queue_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
                return
            w = getattr(w, "master", None)

    def _progress_label(self, job: Job) -> str:
        if job.progress:
            return job.progress
        if job.status == "queued":
            return "waiting"
        if job.status == "done":
            return "100%"
        return job.status

    def _ensure_pct(self, job: Job) -> int:
        if job.status == "done":
            job.progress_pct = 100
        elif job.status == "queued":
            job.progress_pct = 0
        return max(0, min(100, int(job.progress_pct)))

    def _row_bg(self, job_id: str) -> str:
        return "#cfe8ff" if job_id in self._selected_ids else "#f5f5f5"

    def _refresh_tree(self, *, select_ids: list[str] | None = None) -> None:
        if select_ids is not None:
            self._selected_ids = set(select_ids)
        # Destroy old rows
        for child in self.queue_inner.winfo_children():
            child.destroy()
        self._job_rows.clear()
        for job in self.jobs:
            self._build_job_row(job)
        self.queue_inner.update_idletasks()
        self.queue_canvas.configure(scrollregion=self.queue_canvas.bbox("all"))

    def _build_job_row(self, job: Job) -> None:
        p = Path(job.path)
        src = folder_lang_code(job.src_lang)
        dest = folder_lang_code(job.dest_lang)
        pct = self._ensure_pct(job)

        row = tk.Frame(self.queue_inner, bg=self._row_bg(job.id), padx=4, pady=3)
        row.pack(fill=tk.X, pady=1)

        status_lbl = tk.Label(row, text=job.status, width=12, anchor="w", bg=row["bg"])
        status_lbl.pack(side=tk.LEFT)
        pct_lbl = tk.Label(row, text=f"{pct}%", width=5, anchor="e", bg=row["bg"])
        pct_lbl.pack(side=tk.LEFT)
        bar = ttk.Progressbar(row, mode="determinate", maximum=100, value=pct, length=120)
        bar.pack(side=tk.LEFT, padx=(4, 8))
        detail = tk.Label(
            row,
            text=(
                f"{self._progress_label(job)}  |  {p.name}  |  {src}→{dest}  |  "
                f"{job.position} ({job.y0:.2f}-{job.y1:.2f})  |  {p.parent}"
            ),
            anchor="w",
            bg=row["bg"],
        )
        detail.pack(side=tk.LEFT, fill=tk.X, expand=True)

        def on_click(event, jid=job.id):
            ctrl = (event.state & 0x0004) != 0  # Control
            shift = (event.state & 0x0001) != 0  # Shift
            if ctrl:
                if jid in self._selected_ids:
                    self._selected_ids.discard(jid)
                else:
                    self._selected_ids.add(jid)
            elif shift and self._selected_ids:
                ids = [j.id for j in self.jobs]
                try:
                    anchor = ids.index(next(iter(self._selected_ids)))
                    cur = ids.index(jid)
                except (ValueError, StopIteration):
                    self._selected_ids = {jid}
                else:
                    lo, hi = sorted((anchor, cur))
                    self._selected_ids = set(ids[lo : hi + 1])
            else:
                self._selected_ids = {jid}
            self._restyle_selection()
            n = len(self._selected_ids)
            if n:
                self.status_var.set(f"{n} job(s) selected")

        for w in (row, status_lbl, pct_lbl, detail):
            w.bind("<Button-1>", on_click)

        self._job_rows[job.id] = {
            "frame": row,
            "status": status_lbl,
            "pct": pct_lbl,
            "bar": bar,
            "detail": detail,
        }

    def _restyle_selection(self) -> None:
        for job in self.jobs:
            widgets = self._job_rows.get(job.id)
            if not widgets:
                continue
            bg = self._row_bg(job.id)
            widgets["frame"].configure(bg=bg)
            for key in ("status", "pct", "detail"):
                widgets[key].configure(bg=bg)

    def _update_job_row(self, job: Job) -> None:
        widgets = self._job_rows.get(job.id)
        if not widgets:
            self._refresh_tree()
            return
        pct = self._ensure_pct(job)
        p = Path(job.path)
        src = folder_lang_code(job.src_lang)
        dest = folder_lang_code(job.dest_lang)
        widgets["status"].configure(text=job.status)
        widgets["pct"].configure(text=f"{pct}%")
        widgets["bar"].configure(value=pct)
        widgets["detail"].configure(
            text=(
                f"{self._progress_label(job)}  |  {p.name}  |  {src}→{dest}  |  "
                f"{job.position} ({job.y0:.2f}-{job.y1:.2f})  |  {p.parent}"
            )
        )
        self._restyle_selection()

    def _selected_jobs(self) -> list[Job]:
        return [j for j in self.jobs if j.id in self._selected_ids]

    def _on_select(self, _evt=None) -> None:
        n = len(self._selected_ids)
        if n:
            self.status_var.set(f"{n} job(s) selected")

    def _add_paths(self, paths: list[Path]) -> None:
        settings = self._read_settings()
        if settings is None:
            return
        fps, ocr_w, _, pos, y0, y1 = settings
        src, dest = self._src_code(), self._dest_code()
        existing = {j.path for j in self.jobs}
        added = 0
        for path in paths:
            key = str(path.resolve())
            if key in existing:
                continue
            self.jobs.append(Job.new(path, src, dest, fps, ocr_w, y0, y1, pos))
            existing.add(key)
            added += 1
        self._refresh_tree()
        self._schedule_persist()
        self._append_log(f"Added {added} job(s)")
        self.status_var.set(f"Queue: {len(self.jobs)} job(s)")

    def _add_files(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Select videos",
            filetypes=[
                ("Video", "*.mp4 *.mkv *.avi *.mov *.webm *.m4v"),
                ("All files", "*.*"),
            ],
        )
        if paths:
            self._add_paths([Path(p) for p in paths])

    def _add_folder(self) -> None:
        folder = filedialog.askdirectory(title="Select folder with videos")
        if not folder:
            return
        videos = collect_videos(Path(folder))
        if not videos:
            messagebox.showerror("SoftSub", "No video files found in that folder.")
            return
        self._add_paths(videos)

    def _remove_selected(self) -> None:
        selected = self._selected_jobs()
        if not selected:
            return
        running = [j for j in selected if j.status in BUSY_STATUSES]
        if running:
            messagebox.showwarning("SoftSub", "Pause or Cancel before removing a running job.")
            return
        ids = {j.id for j in selected}
        self.jobs = [j for j in self.jobs if j.id not in ids]
        self._selected_ids -= ids
        self._refresh_tree()
        self._schedule_persist()
        self._append_log(f"Removed {len(ids)} job(s)")

    def _clear_done(self) -> None:
        before = len(self.jobs)
        self.jobs = [j for j in self.jobs if j.status not in ("done", "cancelled")]
        removed = before - len(self.jobs)
        self._refresh_tree()
        self._schedule_persist()
        self._append_log(f"Cleared {removed} completed job(s)")

    def _clear_all(self) -> None:
        if any(j.status in BUSY_STATUSES for j in self.jobs):
            messagebox.showwarning("SoftSub", "Pause or Cancel before clearing the queue.")
            return
        if not self.jobs:
            return
        if not messagebox.askyesno("SoftSub", "Clear the entire job queue?"):
            return
        n = len(self.jobs)
        self.jobs.clear()
        self._selected_ids.clear()
        self._refresh_tree()
        self._schedule_persist()
        self._append_log(f"Cleared queue ({n})")

    def _move_selected(self, direction: int) -> None:
        selected = self._selected_jobs()
        if not selected:
            return
        ids = [j.id for j in selected]
        # Move as a contiguous block: operate on indices
        indices = [i for i, j in enumerate(self.jobs) if j.id in ids]
        if direction < 0:
            if indices[0] == 0:
                return
            for i in indices:
                self.jobs[i - 1], self.jobs[i] = self.jobs[i], self.jobs[i - 1]
        else:
            if indices[-1] == len(self.jobs) - 1:
                return
            for i in reversed(indices):
                self.jobs[i + 1], self.jobs[i] = self.jobs[i], self.jobs[i + 1]
        self._refresh_tree(select_ids=ids)
        self._schedule_persist()

    def _requeue_selected(self) -> None:
        n = 0
        for job in self._selected_jobs():
            if job.status in ("failed", "cancelled", "done", "paused"):
                job.status = "queued"
                job.error = ""
                job.progress = ""
                job.progress_pct = 0
                n += 1
        self._refresh_tree()
        self._schedule_persist()
        self._append_log(f"Re-queued {n} job(s)")

    def _apply_langs_selected(self) -> None:
        settings = self._read_settings()
        if settings is None:
            return
        fps, ocr_w, _, pos, y0, y1 = settings
        src, dest = self._src_code(), self._dest_code()
        n = 0
        for job in self._selected_jobs():
            if job.status in BUSY_STATUSES:
                continue
            job.src_lang = src
            job.dest_lang = dest
            job.fps = fps
            job.workers = ocr_w
            job.position = pos
            job.y0 = y0
            job.y1 = y1
            n += 1
        self._refresh_tree()
        self._schedule_persist()
        self._append_log(f"Updated settings on {n} job(s)")

    # --- Logging ------------------------------------------------------------

    def _append_log(self, msg: str) -> None:
        self.log.insert(tk.END, msg + "\n")
        # Keep log from freezing UI when many OCR lines arrive
        if not hasattr(self, "_log_lines"):
            self._log_lines = 0
        self._log_lines += 1
        if self._log_lines % 8 == 0:
            self.log.see(tk.END)
            # Trim very long logs (keep last ~5000 lines)
            try:
                line_count = int(float(self.log.index("end-1c").split(".")[0]))
                if line_count > 6000:
                    self.log.delete("1.0", f"{line_count - 4000}.0")
            except Exception:
                pass

    def _drain_log(self) -> None:
        try:
            while True:
                self._append_log(self._log_q.get_nowait())
        except queue.Empty:
            pass
        self.after(100, self._drain_log)

    def _check_deps(self) -> None:
        try:
            check_ffmpeg()
            self._log_q.put("FFmpeg ready.")
            if not self.jobs:
                self.status_var.set("Ready — add videos to the queue.")
        except RuntimeError as e:
            self.status_var.set("FFmpeg missing — install before Start.")
            self._log_q.put(str(e))
            messagebox.showwarning(
                "SoftSub — FFmpeg required",
                "FFmpeg is not installed (or not on PATH).\n\n"
                "1) Download: https://www.gyan.dev/ffmpeg/builds/\n"
                "   (ffmpeg-release-essentials.zip)\n"
                "2) Extract, then either add bin to PATH, or copy\n"
                f"   ffmpeg.exe + ffprobe.exe into:\n   {APP_DIR / 'bin'}\n",
            )

    # --- Run controls -------------------------------------------------------

    def _set_running_ui(self, running: bool, *, paused: bool = False) -> None:
        self.start_btn.configure(state=tk.DISABLED if running else tk.NORMAL)
        self.cancel_btn.configure(state=tk.NORMAL if running else tk.DISABLED)
        self.pause_btn.configure(state=tk.NORMAL if (running and not paused) else tk.DISABLED)
        self.resume_btn.configure(state=tk.NORMAL if (running and paused) else tk.DISABLED)

    def _start(self) -> None:
        if self._runner and self._runner.is_alive():
            return
        settings = self._read_settings()
        if settings is None:
            return
        _, _, video_workers, _, _, _ = settings
        pending = [j for j in self.jobs if j.status in ("queued", "failed")]
        # Re-queue failed when starting whole run? Only queued by default; include failed if user wants
        pending = [j for j in self.jobs if j.status == "queued"]
        if not pending:
            messagebox.showinfo("SoftSub", "No queued jobs. Add files or Re-queue failed jobs.")
            return
        try:
            check_ffmpeg()
        except RuntimeError as e:
            messagebox.showerror("SoftSub — FFmpeg missing", str(e))
            return

        self._cancel.clear()
        self._pause.set()
        self.log.delete("1.0", tk.END)

        # Apply current UI settings to queued jobs so Input language / position
        # match what the user set right before Start (not stale "auto" from add-time).
        fps, ocr_w, video_workers, pos, y0, y1 = settings
        src, dest = self._src_code(), self._dest_code()
        for job in pending:
            job.src_lang = src
            job.dest_lang = dest
            job.fps = fps
            job.workers = ocr_w
            job.position = pos
            job.y0 = y0
            job.y1 = y1
        self._refresh_tree()
        self._schedule_persist()

        self._append_log(
            f"Starting {len(pending)} job(s) (concurrent videos={video_workers}, "
            f"input={src}, pos={pos})"
        )
        self.progress.configure(maximum=max(1, len(pending)), value=0)
        self._set_running_ui(True, paused=False)
        self.status_var.set("Running…")

        self._runner = threading.Thread(
            target=self._run_queue, args=(video_workers,), daemon=True
        )
        self._runner.start()

    def _pause_run(self) -> None:
        self._pause.clear()
        for j in self.jobs:
            if j.status in BUSY_STATUSES:
                j.status = "paused"
                if j.progress and not j.progress.startswith("paused"):
                    j.progress = f"paused · {j.progress}"
        self.after(0, lambda: self._refresh_tree())
        self._schedule_persist()
        self._log_q.put("Paused")
        self.status_var.set("Paused")
        self._set_running_ui(True, paused=True)

    def _resume_run(self) -> None:
        for j in self.jobs:
            if j.status == "paused":
                # Resume into a generic busy state; next progress tick sets the real phase
                j.status = "running"
                if j.progress.startswith("paused · "):
                    j.progress = j.progress[len("paused · ") :]
        self._pause.set()
        self.after(0, lambda: self._refresh_tree())
        self._schedule_persist()
        self._log_q.put("Resumed")
        self.status_var.set("Running…")
        self._set_running_ui(True, paused=False)

    def _request_cancel(self) -> None:
        self._cancel.set()
        self._pause.set()  # unblock waiters
        try:
            kill_all_ocr_workers()
        except Exception:
            pass
        self.status_var.set("Cancel requested…")
        self._log_q.put("Cancel requested — stopping OCR workers")

    def _run_queue(self, video_workers: int) -> None:
        ok = fail = cancelled = 0
        done_count = 0
        lock = threading.Lock()
        pending = [j for j in self.jobs if j.status == "queued"]
        total = len(pending)
        self.after(0, lambda: self.progress.configure(maximum=max(1, total), value=0))

        ocr_q: queue.Queue[tuple[Job, str] | None] = queue.Queue()
        translate_q: queue.Queue[tuple[Job, str, object] | None] = queue.Queue()
        for i, job in enumerate(pending, 1):
            ocr_q.put((job, f"[{i}/{total}]"))
        for _ in range(video_workers):
            ocr_q.put(None)

        translate_workers = max(2, video_workers)

        def mark_finished(job: Job, index_label: str, code: int, err: str = "") -> None:
            nonlocal ok, fail, cancelled, done_count
            if self._cancel.is_set() or code == 2:
                job.status = "cancelled"
                job.progress = "cancelled"
                with lock:
                    cancelled += 1
                self._log_q.put(f"{index_label} {Path(job.path).name} — cancelled")
            elif code == 0:
                job.status = "done"
                job.progress = "100%"
                job.progress_pct = 100
                with lock:
                    ok += 1
                dest = folder_lang_code(job.dest_lang)
                self._log_q.put(
                    f"{index_label} {Path(job.path).name} — done → softsub/… + softsub/{dest}"
                )
            else:
                job.status = "failed"
                job.progress = "failed"
                job.error = err or f"exit {code}"
                with lock:
                    fail += 1
                self._log_q.put(f"{index_label} {Path(job.path).name} — failed")
            with lock:
                done_count += 1
                dc = done_count
            self.after(0, lambda v=dc: self.progress.configure(value=v))
            self.after(0, lambda j=job: self._update_job_row(j))
            self._schedule_persist()

        def make_callbacks(job: Job):
            def progress(msg: str) -> None:
                self._log_q.put(msg)

            def on_progress_update(done: int, total_f: int, phase: str) -> None:
                if phase == "OCR" and total_f > 0:
                    frac = done / total_f
                    job.progress_pct = int(5 + 85 * frac)
                    job.progress = f"OCR {int(100 * frac)}%"
                    job.status = "ocr"
                elif phase == "extract":
                    job.progress_pct = 5
                    job.progress = "extracting…"
                    job.status = "extracting"
                elif phase == "merge":
                    job.progress_pct = 92
                    job.progress = "merging…"
                    job.status = "merging"
                elif phase == "translate":
                    job.progress_pct = 96
                    job.progress = "translating…"
                    job.status = "translating"
                elif phase == "done":
                    job.progress_pct = 100
                    job.progress = "100%"
                else:
                    job.progress = phase
                self.after(0, lambda j=job: self._update_job_row(j))

            return progress, on_progress_update

        def ocr_worker() -> None:
            while True:
                item = ocr_q.get()
                if item is None:
                    return
                job, index_label = item

                while not self._pause.is_set() and not self._cancel.is_set():
                    time.sleep(0.2)

                if self._cancel.is_set():
                    mark_finished(job, index_label, 2)
                    continue

                job.status = "running"
                job.error = ""
                job.progress = "starting…"
                job.progress_pct = 1
                self.after(0, lambda j=job: self._update_job_row(j))
                self._schedule_persist()
                self._log_q.put(f"{index_label} {Path(job.path).name} — started")

                progress, on_progress_update = make_callbacks(job)
                try:
                    result = ocr_video(
                        Path(job.path),
                        softsub_root=Path(job.path).parent / "softsub",
                        stem=None,
                        fps=job.fps,
                        y0=job.y0,
                        y1=job.y1,
                        min_conf=0.45,
                        workers=job.workers or default_workers(),
                        src_lang=job.src_lang,
                        dest_lang=job.dest_lang,
                        pause_event=self._pause,
                        cancel_event=self._cancel,
                        progress_cb=progress,
                        progress_update=on_progress_update,
                    )
                    if result.code != 0:
                        mark_finished(job, index_label, result.code)
                        continue
                    # Hand off to translate pool — OCR slot frees for next video
                    job.status = "translating"
                    job.progress = "translating…"
                    job.progress_pct = 96
                    self.after(0, lambda j=job: self._update_job_row(j))
                    self._log_q.put(
                        f"{index_label} {Path(job.path).name} — OCR done, translating "
                        f"(next video can start)"
                    )
                    translate_q.put((job, index_label, result))
                except Exception as e:
                    mark_finished(job, index_label, 1, str(e))

        def translate_worker() -> None:
            while True:
                item = translate_q.get()
                if item is None:
                    return
                job, index_label, result = item
                progress, on_progress_update = make_callbacks(job)
                try:
                    while not self._pause.is_set() and not self._cancel.is_set():
                        time.sleep(0.2)
                    if self._cancel.is_set():
                        mark_finished(job, index_label, 2)
                        continue
                    code = translate_ocr_result(
                        result,
                        pause_event=self._pause,
                        cancel_event=self._cancel,
                        progress_cb=progress,
                        progress_update=on_progress_update,
                    )
                    mark_finished(job, index_label, code)
                except Exception as e:
                    mark_finished(job, index_label, 1, str(e))

        ocr_threads = [
            threading.Thread(target=ocr_worker, daemon=True) for _ in range(max(1, video_workers))
        ]
        tr_threads = [
            threading.Thread(target=translate_worker, daemon=True)
            for _ in range(translate_workers)
        ]
        for t in ocr_threads + tr_threads:
            t.start()
        for t in ocr_threads:
            t.join()
        # OCR done — signal translate workers to exit after draining
        for _ in range(translate_workers):
            translate_q.put(None)
        for t in tr_threads:
            t.join()

        if self._cancel.is_set():
            for j in self.jobs:
                if j.status == "queued":
                    j.status = "cancelled"
                    cancelled += 1

        summary = f"Done. OK={ok}  Failed={fail}  Cancelled={cancelled}"
        self._log_q.put(summary)
        self._save_queue()
        self.after(0, lambda: self._finish(summary))

    def _finish(self, summary: str) -> None:
        self._set_running_ui(False)
        self._refresh_tree()
        self.status_var.set(summary)
        messagebox.showinfo("SoftSub", summary)


def main() -> None:
    # Freeze support for process pool when packaged
    app = SoftSubApp()
    app.mainloop()


if __name__ == "__main__":
    main()
