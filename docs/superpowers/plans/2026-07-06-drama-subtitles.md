# Drama Subtitles Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A drag-and-drop Windows desktop app that turns downloaded Korean/Japanese drama videos into English and/or Chinese `.srt` subtitle files, running entirely on the local machine.

**Architecture:** Two local AI models in a pipeline. `faster-whisper` (Whisper `large-v3`) transcribes the audio in its original language with timestamps; NLLB-200 (via HuggingFace Transformers + PyTorch) translates each timestamped line into the selected target language(s). A pure-Python core (`srt.py`, `paths.py`, `translator.py`, `subtitler.py`) does the work; a `tkinterdnd2` GUI (`app.py`) provides drag-and-drop and progress, running the core on a background thread.

**Tech Stack:** Python 3.11, faster-whisper, transformers, torch (CUDA 12.8 / cu128 build), sentencepiece, tkinterdnd2, pytest. GPU: NVIDIA RTX 5070 (12 GB), with automatic CPU fallback.

## Global Constraints

- **Privacy:** No video, audio, or subtitle text is ever sent to a third party. Only permitted network calls are one-time model downloads from HuggingFace on first run.
- **Offline after setup:** After models are cached, the app must work with no internet.
- **GPU with CPU fallback:** Every model load attempts CUDA first; on any CUDA failure it falls back to CPU and informs the user, never crashes.
- **Target languages (this version):** English (`en`) and Chinese Simplified (`zh`). Keep the language list data-driven so more can be added later.
- **No system ffmpeg dependency:** audio decoding comes from faster-whisper's bundled `av` (PyAV). Do not shell out to a system `ffmpeg`.
- **Subtitle file naming:** always `<video-basename>.<lang>.srt` next to the source video (e.g. `Episode 3.mkv` → `Episode 3.en.srt`, `Episode 3.zh.srt`). Never write a plain `<basename>.srt`.
- **Python version:** 3.11.x (the installed interpreter).
- **Platform:** Windows 11. Scripts are `.cmd`. Paths use `pathlib`.
- **UI responsiveness:** all model work runs off the Tk main thread.

---

## File Structure

- `requirements.txt` — pinned runtime dependencies (except torch, installed via CUDA index in setup.cmd).
- `setup.cmd` — one-time: create venv, install torch (cu128) + requirements.
- `start.cmd` — activate venv, launch `app.py`.
- `src/lang.py` — language registry: user codes ↔ NLLB codes ↔ Whisper codes, display names.
- `src/srt.py` — pure SRT formatting (timestamp + segments → SRT text).
- `src/paths.py` — derive output `.srt` path from a video path + language code.
- `src/translator.py` — `Translator` class wrapping NLLB (load with GPU/CPU fallback; translate a list of strings).
- `src/subtitler.py` — orchestration: transcribe a video, translate segments, write SRT files. Emits progress via callback. GUI-independent.
- `src/app.py` — tkinterdnd2 drag-and-drop window, language checkboxes, queue, threaded processing, progress + results.
- `tests/test_srt.py`, `tests/test_paths.py`, `tests/test_lang.py` — unit tests for the pure modules.
- `README.md` — install once, run, drag files.

`src/` is a package (`src/__init__.py`) so tests import `from src.srt import ...`.

---

## Task 1: Project scaffold, dependencies, and GPU verification

**Files:**
- Create: `requirements.txt`
- Create: `setup.cmd`
- Create: `src/__init__.py` (empty)
- Create: `tests/__init__.py` (empty)
- Create: `scripts/check_env.py`

**Interfaces:**
- Consumes: nothing.
- Produces: a working virtualenv at `venv/` with all runtime deps; `python scripts/check_env.py` reports Python version, torch CUDA availability, and that `faster_whisper` imports.

- [ ] **Step 1: Create `requirements.txt`**

```
faster-whisper==1.1.1
transformers==4.44.2
sentencepiece==0.2.0
tkinterdnd2==0.4.2
pytest==8.3.3
```

(torch is intentionally NOT here — it is installed from the CUDA index in `setup.cmd`.)

- [ ] **Step 2: Create `setup.cmd`**

```bat
@echo off
setlocal
cd /d "%~dp0"

echo === Creating virtual environment (Python 3.11) ===
py -3.11 -m venv venv || python -m venv venv
if errorlevel 1 (echo Failed to create venv & exit /b 1)

call venv\Scripts\activate.bat

echo === Upgrading pip ===
python -m pip install --upgrade pip

echo === Installing PyTorch (CUDA 12.8 build for RTX 5070) ===
pip install torch --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 (echo Torch install failed & exit /b 1)

echo === Installing remaining dependencies ===
pip install -r requirements.txt
if errorlevel 1 (echo Dependency install failed & exit /b 1)

echo === Verifying environment ===
python scripts\check_env.py

echo.
echo Setup complete. Run start.cmd to launch the app.
endlocal
```

- [ ] **Step 3: Create `scripts/check_env.py`**

```python
import sys

print(f"Python: {sys.version.split()[0]}")

try:
    import torch
    print(f"torch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
except Exception as e:  # pragma: no cover - environment probe
    print(f"torch import FAILED: {e}")

try:
    import faster_whisper  # noqa: F401
    print("faster_whisper: OK")
except Exception as e:  # pragma: no cover - environment probe
    print(f"faster_whisper import FAILED: {e}")

try:
    import tkinterdnd2  # noqa: F401
    print("tkinterdnd2: OK")
except Exception as e:  # pragma: no cover - environment probe
    print(f"tkinterdnd2 import FAILED: {e}")
```

- [ ] **Step 4: Create empty package markers**

Create `src/__init__.py` and `tests/__init__.py` as empty files.

- [ ] **Step 5: Run setup**

Run: `cmd //c setup.cmd`
Expected: installs complete; final output includes `CUDA available: True` and `GPU: NVIDIA GeForce RTX 5070`, `faster_whisper: OK`, `tkinterdnd2: OK`.
If `CUDA available: False`: the app will still work on CPU (slower). Note it and continue — the fallback paths in later tasks cover this.

- [ ] **Step 6: Commit**

```bash
git add requirements.txt setup.cmd scripts/check_env.py src/__init__.py tests/__init__.py
git commit -m "chore: project scaffold, dependencies, and env check"
```

---

## Task 2: Language registry (`src/lang.py`)

**Files:**
- Create: `src/lang.py`
- Test: `tests/test_lang.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `TARGETS: list[str]` = `["en", "zh"]` (selectable output languages, in display order).
  - `display_name(code: str) -> str` — e.g. `"en" -> "English"`, `"zh" -> "Chinese"`.
  - `nllb_code(code: str) -> str` — maps user/Whisper codes to NLLB codes. Raises `KeyError` for unknown.
  - `whisper_to_nllb(whisper_lang: str) -> str` — maps a Whisper-detected source code (`"ko"`, `"ja"`, `"en"`, `"zh"`) to its NLLB code.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_lang.py
import pytest
from src import lang


def test_targets_are_en_and_zh():
    assert lang.TARGETS == ["en", "zh"]


def test_display_names():
    assert lang.display_name("en") == "English"
    assert lang.display_name("zh") == "Chinese"


def test_nllb_codes_for_targets():
    assert lang.nllb_code("en") == "eng_Latn"
    assert lang.nllb_code("zh") == "zho_Hans"


def test_whisper_source_to_nllb():
    assert lang.whisper_to_nllb("ko") == "kor_Hang"
    assert lang.whisper_to_nllb("ja") == "jpn_Jpan"
    assert lang.whisper_to_nllb("en") == "eng_Latn"
    assert lang.whisper_to_nllb("zh") == "zho_Hans"


def test_unknown_code_raises():
    with pytest.raises(KeyError):
        lang.nllb_code("xx")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `venv\Scripts\python -m pytest tests/test_lang.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.lang'`.

- [ ] **Step 3: Write minimal implementation**

```python
# src/lang.py
"""Language code registry mapping user codes, Whisper codes, and NLLB codes."""

# NLLB (FLORES-200) codes keyed by short code.
_NLLB = {
    "en": "eng_Latn",
    "zh": "zho_Hans",
    "ko": "kor_Hang",
    "ja": "jpn_Jpan",
}

_DISPLAY = {
    "en": "English",
    "zh": "Chinese",
    "ko": "Korean",
    "ja": "Japanese",
}

# Output languages the user can select, in display order.
TARGETS = ["en", "zh"]


def display_name(code: str) -> str:
    return _DISPLAY[code]


def nllb_code(code: str) -> str:
    return _NLLB[code]


def whisper_to_nllb(whisper_lang: str) -> str:
    return _NLLB[whisper_lang]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `venv\Scripts\python -m pytest tests/test_lang.py -v`
Expected: PASS (5 passed).

- [ ] **Step 5: Commit**

```bash
git add src/lang.py tests/test_lang.py
git commit -m "feat: language code registry"
```

---

## Task 3: SRT formatting (`src/srt.py`)

**Files:**
- Create: `src/srt.py`
- Test: `tests/test_srt.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `format_timestamp(seconds: float) -> str` — SRT timestamp `"HH:MM:SS,mmm"`.
  - `Segment` = a simple structure with `.start: float`, `.end: float`, `.text: str`. Implemented as `@dataclass class Segment`.
  - `segments_to_srt(segments: list[Segment]) -> str` — full SRT document text (1-based indices, blank line between entries, trailing newline).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_srt.py
from src.srt import format_timestamp, segments_to_srt, Segment


def test_format_timestamp_zero():
    assert format_timestamp(0) == "00:00:00,000"


def test_format_timestamp_with_ms_and_minutes():
    # 1 hour, 2 minutes, 3 seconds, 456 ms
    assert format_timestamp(3723.456) == "01:02:03,456"


def test_format_timestamp_rounds_milliseconds():
    assert format_timestamp(1.2345) == "00:00:01,234"


def test_segments_to_srt_basic():
    segs = [
        Segment(start=0.0, end=1.5, text="Hello"),
        Segment(start=1.5, end=3.0, text="World"),
    ]
    expected = (
        "1\n"
        "00:00:00,000 --> 00:00:01,500\n"
        "Hello\n"
        "\n"
        "2\n"
        "00:00:01,500 --> 00:00:03,000\n"
        "World\n"
        "\n"
    )
    assert segments_to_srt(segs) == expected


def test_segments_to_srt_strips_surrounding_whitespace():
    segs = [Segment(start=0.0, end=1.0, text="  spaced  ")]
    assert "spaced\n" in segments_to_srt(segs)
    assert "  spaced" not in segments_to_srt(segs)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `venv\Scripts\python -m pytest tests/test_srt.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.srt'`.

- [ ] **Step 3: Write minimal implementation**

```python
# src/srt.py
"""Pure SRT subtitle formatting helpers."""
from dataclasses import dataclass


@dataclass
class Segment:
    start: float
    end: float
    text: str


def format_timestamp(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    total_ms = int(seconds * 1000)  # truncate, do not round up
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def segments_to_srt(segments: list[Segment]) -> str:
    parts = []
    for i, seg in enumerate(segments, start=1):
        start = format_timestamp(seg.start)
        end = format_timestamp(seg.end)
        text = seg.text.strip()
        parts.append(f"{i}\n{start} --> {end}\n{text}\n\n")
    return "".join(parts)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `venv\Scripts\python -m pytest tests/test_srt.py -v`
Expected: PASS (5 passed).

- [ ] **Step 5: Commit**

```bash
git add src/srt.py tests/test_srt.py
git commit -m "feat: SRT formatting"
```

---

## Task 4: Output path derivation (`src/paths.py`)

**Files:**
- Create: `src/paths.py`
- Test: `tests/test_paths.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `subtitle_path(video: str | Path, lang: str) -> Path` — returns `<parent>/<stem>.<lang>.srt` next to the video. Handles video names containing dots (only the final extension is replaced).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_paths.py
from pathlib import Path
from src.paths import subtitle_path


def test_basic_mkv():
    assert subtitle_path("C:/vids/Episode 3.mkv", "en") == Path("C:/vids/Episode 3.en.srt")


def test_chinese_suffix():
    assert subtitle_path("C:/vids/Episode 3.mkv", "zh") == Path("C:/vids/Episode 3.zh.srt")


def test_name_with_dots():
    # Only the final extension is replaced.
    assert subtitle_path("C:/vids/Show.S01.E02.1080p.mp4", "en") == Path(
        "C:/vids/Show.S01.E02.1080p.en.srt"
    )


def test_accepts_path_object():
    assert subtitle_path(Path("/a/b.mp4"), "zh") == Path("/a/b.zh.srt")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `venv\Scripts\python -m pytest tests/test_paths.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.paths'`.

- [ ] **Step 3: Write minimal implementation**

```python
# src/paths.py
"""Derive subtitle output paths from a source video path."""
from pathlib import Path


def subtitle_path(video, lang: str) -> Path:
    p = Path(video)
    return p.with_name(f"{p.stem}.{lang}.srt")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `venv\Scripts\python -m pytest tests/test_paths.py -v`
Expected: PASS (4 passed).

- [ ] **Step 5: Commit**

```bash
git add src/paths.py tests/test_paths.py
git commit -m "feat: subtitle output path derivation"
```

---

## Task 5: Translator (`src/translator.py`)

**Files:**
- Create: `src/translator.py`

**Interfaces:**
- Consumes: `src.lang.nllb_code`, `src.lang.whisper_to_nllb`.
- Produces:
  - `class Translator`:
    - `__init__(self, model_name: str = "facebook/nllb-200-distilled-600M")` — loads tokenizer + model, selecting CUDA if available else CPU. Records `self.device`.
    - `translate(self, texts: list[str], src_lang_nllb: str, tgt_lang_nllb: str) -> list[str]` — batch-translate. Returns a list the same length as `texts`. Empty input returns `[]`.
  - Model/tokenizer are loaded once per `Translator` instance (reused across calls).

This task has no unit test (it requires the ~2.5 GB model). It is exercised by the Task 8 integration test. Keep the code minimal and obviously correct.

- [ ] **Step 1: Write the implementation**

```python
# src/translator.py
"""NLLB-200 translation wrapped for batch subtitle translation.

Runs fully locally. GPU when available, CPU fallback otherwise.
"""
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


class Translator:
    def __init__(self, model_name: str = "facebook/nllb-200-distilled-600M"):
        import torch

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        try:
            self.model = model.to(self.device)
        except Exception:
            # Any CUDA placement failure: fall back to CPU rather than crash.
            self.device = "cpu"
            self.model = model.to("cpu")

    def translate(self, texts, src_lang_nllb: str, tgt_lang_nllb: str):
        if not texts:
            return []
        self.tokenizer.src_lang = src_lang_nllb
        bos = self.tokenizer.convert_tokens_to_ids(tgt_lang_nllb)

        out = []
        batch_size = 16
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            inputs = self.tokenizer(
                chunk, return_tensors="pt", padding=True, truncation=True
            ).to(self.device)
            generated = self.model.generate(
                **inputs,
                forced_bos_token_id=bos,
                max_length=512,
            )
            decoded = self.tokenizer.batch_decode(
                generated, skip_special_tokens=True
            )
            out.extend(decoded)
        return out
```

- [ ] **Step 2: Smoke-check import (no model download yet)**

Run: `venv\Scripts\python -c "from src.translator import Translator; print('import OK')"`
Expected: `import OK` (this does not load the model).

- [ ] **Step 3: Commit**

```bash
git add src/translator.py
git commit -m "feat: NLLB translator with GPU/CPU fallback"
```

---

## Task 6: Subtitler orchestration (`src/subtitler.py`)

**Files:**
- Create: `src/subtitler.py`

**Interfaces:**
- Consumes: `src.srt` (`Segment`, `segments_to_srt`), `src.paths.subtitle_path`, `src.translator.Translator`, `src.lang` (`whisper_to_nllb`, `nllb_code`).
- Produces:
  - `class Subtitler`:
    - `__init__(self, model_size: str = "large-v3")` — lazily holds config; models load on first use (`_ensure_models`).
    - `_ensure_models(self)` — loads faster-whisper `WhisperModel` (try `device="cuda", compute_type="float16"`, except → `device="cpu", compute_type="int8"`) and a `Translator`. Records `self.device`.
    - `process(self, video_path: str, targets: list[str], progress=None) -> dict` — returns
      `{"video": str, "written": {lang: path_str}, "errors": {lang: message}, "detected": str}`.
      `progress` is an optional `callable(stage: str, fraction: float)` where `stage` ∈ `{"transcribe","translate","write"}` and `fraction` ∈ [0,1].
- Behavior of `process`:
  1. Ensure models.
  2. Transcribe: `segments, info = model.transcribe(video_path, task="transcribe")`. Collect into `list[Segment]` (original-language text). `info.language` is the detected source. Call `progress("transcribe", ...)` as segments arrive.
  3. For each target lang: translate the segment texts (`Translator.translate`), build new `Segment`s reusing original start/end, write `segments_to_srt` to `subtitle_path(video, lang)` (UTF-8). Record in `written`. On exception for a lang, record `errors[lang] = str(e)` and continue.
  4. Return the result dict.

No unit test (requires models + a media file). Covered by Task 8 integration test.

- [ ] **Step 1: Write the implementation**

```python
# src/subtitler.py
"""Orchestrates transcription + translation into SRT files for one video."""
from pathlib import Path

from faster_whisper import WhisperModel

from src.srt import Segment, segments_to_srt
from src.paths import subtitle_path
from src.translator import Translator
from src.lang import whisper_to_nllb, nllb_code


class Subtitler:
    def __init__(self, model_size: str = "large-v3"):
        self.model_size = model_size
        self.model = None
        self.translator = None
        self.device = None

    def _ensure_models(self):
        if self.model is None:
            try:
                self.model = WhisperModel(
                    self.model_size, device="cuda", compute_type="float16"
                )
                self.device = "cuda"
            except Exception:
                self.model = WhisperModel(
                    self.model_size, device="cpu", compute_type="int8"
                )
                self.device = "cpu"
        if self.translator is None:
            self.translator = Translator()

    def process(self, video_path: str, targets, progress=None) -> dict:
        self._ensure_models()
        result = {
            "video": str(video_path),
            "written": {},
            "errors": {},
            "detected": None,
        }

        segments_iter, info = self.model.transcribe(
            video_path, task="transcribe"
        )
        result["detected"] = info.language
        total = info.duration or 0.0

        originals = []
        for seg in segments_iter:
            originals.append(Segment(start=seg.start, end=seg.end, text=seg.text))
            if progress and total:
                progress("transcribe", min(seg.end / total, 1.0))

        try:
            src_nllb = whisper_to_nllb(info.language)
        except KeyError:
            # Unknown source language: translate treating it as-is is unsafe,
            # so report per-target errors and stop.
            for lang in targets:
                result["errors"][lang] = f"Unsupported source language: {info.language}"
            return result

        texts = [s.text for s in originals]

        for idx, lang in enumerate(targets):
            try:
                if progress:
                    progress("translate", (idx) / max(len(targets), 1))
                translated = self.translator.translate(
                    texts, src_nllb, nllb_code(lang)
                )
                new_segs = [
                    Segment(start=o.start, end=o.end, text=t)
                    for o, t in zip(originals, translated)
                ]
                out_path = subtitle_path(video_path, lang)
                Path(out_path).write_text(
                    segments_to_srt(new_segs), encoding="utf-8"
                )
                result["written"][lang] = str(out_path)
            except Exception as e:  # one language failing must not kill others
                result["errors"][lang] = str(e)

        if progress:
            progress("write", 1.0)
        return result
```

- [ ] **Step 2: Smoke-check import**

Run: `venv\Scripts\python -c "from src.subtitler import Subtitler; print('import OK')"`
Expected: `import OK`.

- [ ] **Step 3: Commit**

```bash
git add src/subtitler.py
git commit -m "feat: subtitler orchestration (transcribe + translate -> SRT)"
```

---

## Task 7: Drag-and-drop GUI (`src/app.py`) + `start.cmd`

**Files:**
- Create: `src/app.py`
- Create: `start.cmd`

**Interfaces:**
- Consumes: `src.subtitler.Subtitler`, `src.lang` (`TARGETS`, `display_name`).
- Produces: a runnable GUI (`venv\Scripts\python -m src.app`).
- Behavior:
  - Window titled "Drama Subtitles".
  - A row of checkboxes, one per `lang.TARGETS`, labelled via `display_name`, all checked by default.
  - A drop zone label: "Drag video files here".
  - A scrolling status text area.
  - On drop: parse dropped paths (tkinterdnd2 gives a brace-wrapped, space-separated string), enqueue them, and process on a single background worker thread (one `Subtitler`, reused). At least one language must be checked, else show a message and skip.
  - Progress/results are posted back to the UI thread via a thread-safe `queue.Queue` polled with `root.after`.
  - Per file: on success append `✓ <name>: wrote en, zh`; on error append `✗ <name>: <error>`.

- [ ] **Step 1: Write the GUI**

```python
# src/app.py
"""Drama Subtitles — drag-and-drop desktop app."""
import queue
import threading
from pathlib import Path

from tkinterdnd2 import DND_FILES, TkinterDnD
import tkinter as tk
from tkinter import ttk

from src.subtitler import Subtitler
from src import lang


def parse_drop(data: str):
    """tkinterdnd2 encodes paths space-separated, braces around paths with spaces."""
    paths = []
    token = ""
    in_brace = False
    for ch in data:
        if ch == "{":
            in_brace = True
        elif ch == "}":
            in_brace = False
            paths.append(token)
            token = ""
        elif ch == " " and not in_brace:
            if token:
                paths.append(token)
                token = ""
        else:
            token += ch
    if token:
        paths.append(token)
    return [p for p in paths if p]


class App:
    def __init__(self, root):
        self.root = root
        root.title("Drama Subtitles")
        root.geometry("560x420")

        self.msg_queue = queue.Queue()
        self.job_queue = queue.Queue()
        self.subtitler = None
        self.worker_started = False

        top = ttk.Frame(root, padding=10)
        top.pack(fill="x")
        ttk.Label(top, text="Subtitle languages:").pack(side="left")
        self.lang_vars = {}
        for code in lang.TARGETS:
            var = tk.BooleanVar(value=True)
            self.lang_vars[code] = var
            ttk.Checkbutton(
                top, text=lang.display_name(code), variable=var
            ).pack(side="left", padx=6)

        self.drop = tk.Label(
            root,
            text="\n\nDrag video files here\n\n",
            relief="ridge",
            borderwidth=2,
        )
        self.drop.pack(fill="x", padx=10, pady=10)
        self.drop.drop_target_register(DND_FILES)
        self.drop.dnd_bind("<<Drop>>", self.on_drop)

        self.status = tk.Text(root, height=14, state="disabled")
        self.status.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        self.root.after(100, self.poll_messages)

    def log(self, text):
        self.status.configure(state="normal")
        self.status.insert("end", text + "\n")
        self.status.see("end")
        self.status.configure(state="disabled")

    def selected_targets(self):
        return [c for c in lang.TARGETS if self.lang_vars[c].get()]

    def on_drop(self, event):
        targets = self.selected_targets()
        if not targets:
            self.log("Please select at least one subtitle language.")
            return
        files = parse_drop(event.data)
        for f in files:
            self.job_queue.put((f, targets))
            self.log(f"Queued: {Path(f).name}")
        self.ensure_worker()

    def ensure_worker(self):
        if not self.worker_started:
            self.worker_started = True
            threading.Thread(target=self.worker, daemon=True).start()

    def worker(self):
        self.msg_queue.put(("log", "Loading models (first run downloads them)..."))
        self.subtitler = Subtitler()
        while True:
            video, targets = self.job_queue.get()
            name = Path(video).name
            self.msg_queue.put(("log", f"Processing: {name}"))

            def progress(stage, frac, name=name):
                self.msg_queue.put(("log", f"  {name}: {stage} {int(frac*100)}%"))

            try:
                res = self.subtitler.process(video, targets, progress=progress)
                if res["written"]:
                    langs = ", ".join(res["written"].keys())
                    self.msg_queue.put(("log", f"OK  {name}: wrote {langs}"))
                for lg, err in res["errors"].items():
                    self.msg_queue.put(("log", f"ERR {name} [{lg}]: {err}"))
            except Exception as e:
                self.msg_queue.put(("log", f"ERR {name}: {e}"))

    def poll_messages(self):
        try:
            while True:
                kind, payload = self.msg_queue.get_nowait()
                if kind == "log":
                    self.log(payload)
        except queue.Empty:
            pass
        self.root.after(100, self.poll_messages)


def main():
    root = TkinterDnD.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Create `start.cmd`**

```bat
@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat
python -m src.app
```

- [ ] **Step 3: Launch and verify the window opens**

Run: `cmd //c start.cmd`
Expected: a "Drama Subtitles" window appears with two checkboxes (English, Chinese, both checked) and a "Drag video files here" area. Close it after confirming. (Do not process a file yet — that is Task 8.)

- [ ] **Step 4: Commit**

```bash
git add src/app.py start.cmd
git commit -m "feat: drag-and-drop GUI"
```

---

## Task 8: End-to-end integration test + README

**Files:**
- Create: `README.md`
- Create: `scripts/smoke_translate.py` (tiny translator check that downloads NLLB and verifies one translation)

**Interfaces:**
- Consumes: everything above.
- Produces: a verified working pipeline + user documentation.

- [ ] **Step 1: Translator smoke test**

Create `scripts/smoke_translate.py`:

```python
from src.translator import Translator
from src.lang import whisper_to_nllb, nllb_code

t = Translator()
print("device:", t.device)
out = t.translate(["안녕하세요"], whisper_to_nllb("ko"), nllb_code("en"))
print("ko->en:", out)
out = t.translate(["안녕하세요"], whisper_to_nllb("ko"), nllb_code("zh"))
print("ko->zh:", out)
```

Run: `venv\Scripts\python scripts\smoke_translate.py`
Expected: downloads the NLLB model once, prints `device: cuda` (or `cpu`), and prints a plausible English greeting (e.g. "Hello") and a Chinese greeting (e.g. "你好"). Non-empty, non-identical to the Korean input.

- [ ] **Step 2: Full pipeline test on a short clip**

Obtain or create a short (~30–60s) Korean or Japanese audio/video clip. Save it as `test_clip.mp4` in the project root (this file is gitignored — add `test_clip.*` to `.gitignore` first).

Run: `venv\Scripts\python -c "from src.subtitler import Subtitler; import json; print(json.dumps(Subtitler().process('test_clip.mp4', ['en','zh']), ensure_ascii=False, indent=2))"`
Expected: prints a result dict with `detected` set (e.g. `ko`/`ja`), `written` containing paths for `en` and `zh`, and empty `errors`. Files `test_clip.en.srt` and `test_clip.zh.srt` exist next to the clip.

- [ ] **Step 3: Verify SRT is valid and loads**

Open `test_clip.en.srt` in a text editor: confirm it has numbered entries, `HH:MM:SS,mmm --> HH:MM:SS,mmm` timing lines, and English text. Open `test_clip.mp4` in VLC and confirm VLC auto-loads the subtitle (or Subtitle → Add Subtitle File).

- [ ] **Step 4: GUI end-to-end**

Run `cmd //c start.cmd`, ensure both languages checked, drag `test_clip.mp4` onto the window. Expected: status shows loading → transcribe % → OK line; both `.srt` files are (re)written next to the clip.

- [ ] **Step 5: Write `README.md`**

```markdown
# Drama Subtitles

Turn downloaded Korean/Japanese drama videos into **English and Chinese subtitles** — entirely on your own PC. Your videos are never uploaded anywhere.

## One-time setup
1. Make sure Python 3.11 is installed.
2. Double-click **`setup.cmd`** (installs everything; first run downloads ~5 GB of AI models and may take a while).

## Use it
1. Double-click **`start.cmd`**.
2. Tick the languages you want (English, Chinese).
3. Drag one or more video files onto the window.
4. When it says `OK`, the subtitle files (`<video>.en.srt`, `<video>.zh.srt`) are next to your video. Most players (e.g. VLC) load them automatically.

## Notes
- First run downloads the AI models; after that it works fully offline.
- With your NVIDIA GPU, expect a few minutes per episode. Without a GPU it still works but is slower.
- Nothing about your videos leaves your computer.
```

- [ ] **Step 6: Update `.gitignore` and commit**

Add `test_clip.*` and `models/` to `.gitignore` if present.

```bash
git add README.md scripts/smoke_translate.py .gitignore
git commit -m "docs: README and integration smoke tests"
```

---

## Self-Review Notes

- **Spec coverage:** privacy/offline (Global Constraints + README + local models) ✓; English+Chinese output (Task 2 `TARGETS`, Task 6 per-target loop) ✓; transcribe-original-then-translate pipeline (Task 6) ✓; auto-detect source language (Task 6 `info.language`) ✓; GPU with CPU fallback (Tasks 5, 6) ✓; drag-and-drop window with checkboxes + progress + per-file errors (Task 7) ✓; `.<lang>.srt` naming next to video (Task 4, Task 6) ✓; no system ffmpeg (faster-whisper `av`, Global Constraints) ✓; setup.cmd/start.cmd (Tasks 1, 7) ✓; unit tests for pure modules (Tasks 2–4) ✓; manual integration test (Task 8) ✓.
- **Placeholder scan:** no TBD/TODO; all code shown in full.
- **Type consistency:** `Segment(start,end,text)` used identically in srt/subtitler; `Translator.translate(texts, src_nllb, tgt_nllb)` signature matches call in subtitler; `subtitle_path(video, lang)` signature matches usage; `process(video, targets, progress)` return dict keys (`written`/`errors`/`detected`) match GUI usage in Task 7.
- **Known runtime risk:** faster-whisper GPU on Blackwell depends on ctranslate2/cuDNN; if CUDA init fails the Task 6 fallback runs Whisper on CPU (int8). Translation GPU uses PyTorch cu128 (official Blackwell support). Both degrade gracefully.
