"""NLLB-200 translation wrapped for batch subtitle translation.

Runs fully locally. GPU when available, CPU fallback otherwise.
"""
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


class Translator:
    def __init__(self, model_name: str = "facebook/nllb-200-distilled-600M"):
        import torch

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        try:
            self.model = model.to(self.device)
        except Exception:
            # Any CUDA placement failure: fall back to CPU rather than crash.
            self.device = "cpu"
            self.model = model.to("cpu")

    def translate(self, texts, src_lang_nllb: str, tgt_lang_nllb: str):
        if not texts:
            return []
        self.tokenizer.src_lang = src_lang_nllb
        bos = self.tokenizer.convert_tokens_to_ids(tgt_lang_nllb)

        out = []
        batch_size = 16
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            inputs = self.tokenizer(
                chunk, return_tensors="pt", padding=True, truncation=True
            ).to(self.device)
            generated = self.model.generate(
                **inputs,
                forced_bos_token_id=bos,
                max_length=512,
            )
            decoded = self.tokenizer.batch_decode(
                generated, skip_special_tokens=True
            )
            out.extend(decoded)
        return out
