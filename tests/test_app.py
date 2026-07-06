from src.app import parse_drop


def test_single_path():
    assert parse_drop("C:/a/b.mp4") == ["C:/a/b.mp4"]


def test_braced_path_with_spaces():
    assert parse_drop("{C:/my videos/ep 1.mkv}") == ["C:/my videos/ep 1.mkv"]


def test_multiple_plain_paths():
    assert parse_drop("C:/a.mp4 C:/b.mp4") == ["C:/a.mp4", "C:/b.mp4"]


def test_mixed_braced_and_plain():
    assert parse_drop("{C:/a b/1.mkv} C:/c.mp4") == ["C:/a b/1.mkv", "C:/c.mp4"]


def test_empty_string():
    assert parse_drop("") == []
