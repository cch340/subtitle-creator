"""Derive subtitle output paths from a source video path."""
from pathlib import Path


def subtitle_path(video, lang: str) -> Path:
    p = Path(video)
    return p.with_name(f"{p.stem}.{lang}.srt")
