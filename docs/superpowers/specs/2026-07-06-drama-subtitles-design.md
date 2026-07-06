# Drama Subtitles — Design

**Date:** 2026-07-06
**Status:** Approved (pending spec review)

## Goal

Let the user watch downloaded Korean or Japanese drama video files with **English and/or Chinese subtitles**. The app takes a local video file, listens to the audio, and produces `.srt` subtitle file(s) in the selected language(s), placed next to the video, which any player (VLC, etc.) loads automatically. Everything runs locally; no video or audio is sent to any third party.

## Users & context

- Single user, personal use on their own Windows 11 PC.
- Watches **downloaded video files** (.mp4/.mkv/etc.) locally.
- Hardware: NVIDIA RTX 5070 (12 GB VRAM), Python 3.11.9. No system ffmpeg installed.
- No internet dependency required at run time; no per-episode cost.

## Approach

Two local models, one pipeline. Both run on the GPU; both are downloaded once and then work offline. No video/audio/text is sent to any third party.

**Step 1 — Speech to text:** `faster-whisper` (CTranslate2 implementation of OpenAI Whisper).
- Runs in **transcribe mode** to produce **original-language** text (Korean or Japanese) with timestamps. (Not Whisper's built-in translate mode, because that only outputs English; transcribing the original lets Step 2 target any language and gives better Chinese quality.)
- Uses the `large-v3` model (fits comfortably in 12 GB), on GPU (`device="cuda"`, `compute_type="float16"`).
- Bundles audio decoding (via its dependencies), so a separate system ffmpeg install is **not required**.
- **Language auto-detection:** the app does not ask the user to pick Korean vs Japanese; Whisper detects it. The detected language tells Step 2 the source language.

**Step 2 — Translation:** NLLB-200 (Meta's "No Language Left Behind"), distilled-600M variant, run via HuggingFace Transformers + PyTorch. PyTorch has official GPU support for the RTX 5070 (Blackwell), making it the most reliable local GPU path on this hardware.
- Translates each transcribed segment from the detected source (Korean `kor_Hang` / Japanese `jpn_Jpan`) into the selected target language(s): English (`eng_Latn`) and/or Chinese (`zho_Hans`).
- Fully offline. Segment timestamps from Step 1 are preserved; only the text is translated.
- NLLB is used for **all** target languages (including English) for a single consistent code path.

**Target languages (this version):** English and Chinese (Simplified). The design keeps the target list data-driven so more NLLB languages can be added later without structural change.

**GPU risk & fallback:** The RTX 5070 is a very new card; GPU acceleration libraries can lag on new hardware. The core must **degrade gracefully**: attempt CUDA first, and if CUDA initialization fails, fall back to CPU (`device="cpu"`, `compute_type="int8"`) with a clear message to the user rather than crashing. Functionality is preserved either way; only speed differs.

## Interface

A **drag-and-drop desktop window** titled "Drama Subtitles":
1. Language checkboxes at the top: **☑ English  ☑ Chinese** (both on by default; at least one must stay selected).
2. User drags one or more video files onto the window.
3. Files queue and process one at a time.
4. A per-file progress indicator shows current file name and stage/progress (transcribing → translating).
5. On completion, one `.srt` per selected language is written **next to the source video**, base name plus a language suffix: `Episode 3.en.srt` (English) and `Episode 3.zh.srt` (Chinese). The suffix is always used, so multiple languages coexist and existing files with the plain name are never touched. If a suffixed file already exists it is overwritten (it was produced by this app).
6. Errors for one file do not stop the others; each file reports success or failure.

## Components

- **`subtitler.py`** — Core logic. Pure function-style module with no GUI dependency.
  - Input: a video file path, a list of target languages (e.g. `["en", "zh"]`), and an optional progress callback.
  - Behavior: load models (GPU with CPU fallback), Step 1 transcribe original language, Step 2 translate segments into each target language, format each as SRT, write one `.srt` per language (suffixed) next to the video.
  - Output: list of written `.srt` paths (or a per-file error result).
  - Independently testable without the GUI.
- **`translator.py`** — Wraps the NLLB-200 model: maps source/target language codes, translates a batch of text segments. GPU with CPU fallback. No GUI, no Whisper dependency — testable in isolation.
- **`app.py`** — Drag-and-drop GUI. Depends on `subtitler.py`. Handles the window, language checkboxes, the file queue, progress display, and per-file success/error reporting. Runs transcription/translation off the UI thread so the window stays responsive.
- **`requirements.txt`** — Python dependencies.
- **`setup.cmd`** — One-click first-time setup: creates/uses a virtual environment and installs dependencies (including the correct GPU-enabled build).
- **`start.cmd`** — Launches the app.
- **`README.md`** — Short usage: run setup once, then start, then drag files.

## Data flow

```
video file (KR/JP audio)
   → app.py (drag-drop, queue, selected languages)
   → subtitler.py Step 1: faster-whisper large-v3 transcribe → original-language
        segments (start/end timestamps + KR/JP text), GPU→CPU fallback
   → translator.py Step 2: NLLB-200 translates each segment → each target language
   → write one "<basename>.<lang>.srt" per selected language, next to the video
   → player loads them automatically
```

## Error handling

- **No GPU / CUDA fails:** fall back to CPU, inform the user it will be slower; do not crash.
- **Unreadable / non-media file dropped:** report that file as failed, continue with the rest.
- **Subtitle files:** always written with a language suffix (`.en.srt` / `.zh.srt`), so a pre-existing plain `.srt` is never touched.
- **Translation fails for a language:** report that language as failed for the file; still write the languages that succeeded.
- **Model download (first run):** both models are fetched once and cached; the UI indicates a first-run download may take a while.

## Testing

- **Core (`subtitler.py`):** unit-test SRT formatting (timestamp formatting, segment→SRT text) with fabricated segment data — no model or GPU needed. Test output path derivation per language (`video path + "en" → <basename>.en.srt`). Test the fallback decision logic.
- **Translator (`translator.py`):** unit-test the language-code mapping (`"en" → eng_Latn`, `"zh" → zho_Hans`, `detected "ko" → kor_Hang`). Model inference itself is covered by the integration test.
- **Integration (manual):** run one short real Korean/Japanese clip end-to-end with both languages selected; confirm playable `.en.srt` and `.zh.srt` are produced and load in VLC.

## Out of scope (YAGNI)

- Streaming-site / in-browser subtitles.
- Real-time / live screen-audio subtitling.
- Editing subtitles inside the app.
- Target languages beyond English and Chinese (the design leaves room to add more NLLB languages later, but this version ships only these two).
- Burning subtitles into the video.
