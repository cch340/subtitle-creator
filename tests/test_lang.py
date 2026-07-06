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
