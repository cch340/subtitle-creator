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
