from src.translator import Translator
from src.lang import whisper_to_nllb, nllb_code

t = Translator()
print("device:", t.device)
out = t.translate(["안녕하세요"], whisper_to_nllb("ko"), nllb_code("en"))
print("ko->en:", out)
out = t.translate(["안녕하세요"], whisper_to_nllb("ko"), nllb_code("zh"))
print("ko->zh:", out)
