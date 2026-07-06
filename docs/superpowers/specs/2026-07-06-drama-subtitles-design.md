# Drama Subtitles — Design

**Date:** 2026-07-06
**Status:** Approved (pending spec review)

## Goal

Let the user watch downloaded Korean or Japanese drama video files with **English subtitles**. The app takes a local video file, listens to the audio, and produces an English `.srt` subtitle file placed next to the video, which any player (VLC, etc.) loads automatically.

## Users & context

- Single user, personal use on their own Windows 11 PC.
- Watches **downloaded video files** (.mp4/.mkv/etc.) locally.
- Hardware: NVIDIA RTX 5070 (12 GB VRAM), Python 3.11.9. No system ffmpeg installed.
- No internet dependency required at run time; no per-episode cost.

## Approach

**Engine:** `faster-whisper` (CTranslate2 implementation of OpenAI Whisper).
- Runs Whisper in **translate mode**: input Korean/Japanese audio → output **English** text directly. Single step, no separate translation service.
- Uses the `large-v3` model (fits comfortably in 12 GB), on GPU (`device="cuda"`, `compute_type="float16"`).
- Bundles audio decoding (via its dependencies), so a separate system ffmpeg install is **not required**.
- **Language auto-detection:** the app does not ask the user to pick Korean vs Japanese; Whisper detects it.

**GPU risk & fallback:** The RTX 5070 is a very new card; GPU acceleration libraries can lag on new hardware. The core must **degrade gracefully**: attempt CUDA first, and if CUDA initialization fails, fall back to CPU (`device="cpu"`, `compute_type="int8"`) with a clear message to the user rather than crashing. Functionality is preserved either way; only speed differs.

## Interface

A **drag-and-drop desktop window** titled "Drama Subtitles":
1. User drags one or more video files onto the window.
2. Files queue and process one at a time.
3. A per-file progress indicator shows current file name and rough progress.
4. On completion, an English `.srt` is written **next to the source video**, same base name (e.g. `Episode 3.mkv` → `Episode 3.srt`). If that exact file already exists, the app writes to `<basename>.en.srt` instead so no existing subtitle is destroyed.
5. Errors for one file do not stop the others; each file reports success or failure.

## Components

- **`subtitler.py`** — Core logic. Pure function-style module with no GUI dependency.
  - Input: a video file path (+ optional progress callback).
  - Behavior: load model (GPU with CPU fallback), transcribe in translate mode, format segments as SRT, write `.srt` next to the video.
  - Output: path to the written `.srt` (or raises/returns an error result).
  - Independently testable without the GUI.
- **`app.py`** — Drag-and-drop GUI. Depends on `subtitler.py`. Handles the window, the file queue, progress display, and per-file success/error reporting. Runs transcription off the UI thread so the window stays responsive.
- **`requirements.txt`** — Python dependencies.
- **`setup.cmd`** — One-click first-time setup: creates/uses a virtual environment and installs dependencies (including the correct GPU-enabled build).
- **`start.cmd`** — Launches the app.
- **`README.md`** — Short usage: run setup once, then start, then drag files.

## Data flow

```
video file (KR/JP audio)
   → app.py (drag-drop, queue)
   → subtitler.py: faster-whisper large-v3, task=translate, GPU→CPU fallback
   → SRT segments (start/end timestamps + English text)
   → write "<video basename>.srt" next to the video
   → player loads it automatically
```

## Error handling

- **No GPU / CUDA fails:** fall back to CPU, inform the user it will be slower; do not crash.
- **Unreadable / non-media file dropped:** report that file as failed, continue with the rest.
- **Subtitle already exists:** write to `<basename>.en.srt` so the existing file is preserved.
- **Model download (first run):** the model is fetched once and cached; the UI indicates a first-run download may take a while.

## Testing

- **Core (`subtitler.py`):** unit-test SRT formatting (timestamp formatting, segment→SRT text) with fabricated segment data — no model or GPU needed. Test the output path derivation (`video path → .srt path`). Test the fallback decision logic.
- **Integration (manual):** run one short real Korean/Japanese clip end-to-end, confirm a playable `.srt` is produced and loads in VLC.

## Out of scope (YAGNI)

- Streaming-site / in-browser subtitles.
- Real-time / live screen-audio subtitling.
- Editing subtitles inside the app.
- Languages other than English output (auto-detect covers KR/JP input).
- Burning subtitles into the video.
