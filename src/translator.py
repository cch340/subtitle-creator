"""NLLB-200 translation wrapped for batch subtitle translation.

Runs fully locally. GPU when available, CPU fallback otherwise.
"""
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


class Translator:
    def __init__(self, model_name: str = "facebook/nllb-200-distilled-600M"):
        import torch

        try:
            use_cuda = torch.cuda.is_available()
        except Exception:
            # A broken/absent driver can make the availability probe itself throw.
            use_cuda = False
        self.device = "cuda" if use_cuda else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        try:
            self.model = model.to(self.device)
        except Exception:
            # CUDA placement failure: fall back to CPU rather than crash.
            self.device = "cpu"
            self.model = model.to("cpu")

    def _run(self, texts, src_lang_nllb: str, tgt_lang_nllb: str):
        self.tokenizer.src_lang = src_lang_nllb
        bos = self.tokenizer.convert_tokens_to_ids(tgt_lang_nllb)

        out = []
        batch_size = 32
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

    def translate(self, texts, src_lang_nllb: str, tgt_lang_nllb: str):
        if not texts:
            return []
        try:
            return self._run(texts, src_lang_nllb, tgt_lang_nllb)
        except Exception:
            if self.device != "cpu":
                # CUDA runtime failure surfaced during generation (the exact
                # Blackwell risk): degrade to CPU once and retry.
                self.device = "cpu"
                self.model = self.model.to("cpu")
                return self._run(texts, src_lang_nllb, tgt_lang_nllb)
            raise
