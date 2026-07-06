from src.srt import format_timestamp, segments_to_srt, Segment


def test_format_timestamp_zero():
    assert format_timestamp(0) == "00:00:00,000"


def test_format_timestamp_with_ms_and_minutes():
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
