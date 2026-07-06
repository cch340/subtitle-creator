"""Orchestrates transcription + translation into SRT files for one video."""
from pathlib import Path

from faster_whisper import WhisperModel

from src.srt import Segment, segments_to_srt
from src.paths import subtitle_path
from src.translator import Translator
from src.lang import whisper_to_nllb, nllb_code


class Subtitler:
    def __init__(self, model_size: str = "large-v3-turbo"):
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

        # vad_filter skips non-speech (music/silence): faster and avoids
        # hallucinated subtitles over silent stretches common in dramas.
        segments_iter, info = self.model.transcribe(
            video_path, task="transcribe", vad_filter=True
        )
        result["detected"] = info.language
        total = info.duration or 0.0

        originals = []
        for seg in segments_iter:
            originals.append(Segment(start=seg.start, end=seg.end, text=seg.text))
            if progress and total:
                progress("transcribe", min(seg.end / total, 1.0))

        if not originals:
            for lang in targets:
                result["errors"][lang] = "No speech detected in audio"
            return result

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
