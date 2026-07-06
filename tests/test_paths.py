from pathlib import Path
from src.paths import subtitle_path


def test_basic_mkv():
    assert subtitle_path("C:/vids/Episode 3.mkv", "en") == Path("C:/vids/Episode 3.en.srt")


def test_chinese_suffix():
    assert subtitle_path("C:/vids/Episode 3.mkv", "zh") == Path("C:/vids/Episode 3.zh.srt")


def test_name_with_dots():
    assert subtitle_path("C:/vids/Show.S01.E02.1080p.mp4", "en") == Path(
        "C:/vids/Show.S01.E02.1080p.en.srt"
    )


def test_accepts_path_object():
    assert subtitle_path(Path("/a/b.mp4"), "zh") == Path("/a/b.zh.srt")
