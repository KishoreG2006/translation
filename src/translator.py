"""English <-> Tamil machine translation module using IndicTrans2 + glossary restoration."""

from dataclasses import dataclass
import time
from typing import Dict, Optional, Tuple

from src.config import PipelineConfig
from src.preprocess import ProtectedToken, TextPreprocessor


@dataclass
class TranslationResult:
    """Output returned by f_mt(s_2, l_s, l_t)."""

    source_text: str
    translated_text: str
    source_language: str
    target_language: str
    backend_used: str
    latency_sec: float


class IndicTranslator:
    """Translates between English and Tamil using IndicTrans2 with glossary protection."""

    LANG_TAGS = {"en": "eng_Latn", "ta": "tam_Taml"}

    def __init__(self, config: PipelineConfig, preprocessor: TextPreprocessor):
        self.config = config
        self.preprocessor = preprocessor
        self._models: Dict[str, Tuple[object, object, object]] = {}
        self._unavailable_directions = set()

    def _load_direction(self, direction: str) -> Optional[Tuple[object, object, object]]:
        if direction in self._models:
            return self._models[direction]
        if direction in self._unavailable_directions or not self.config.load_heavy_models:
            return None

        model_name = (
            self.config.mt_en_ta_model if direction == "en-ta" else self.config.mt_ta_en_model
        )
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            from IndicTransToolkit import IndicProcessor

            tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            model = AutoModelForSeq2SeqLM.from_pretrained(model_name, trust_remote_code=True)
            model = model.to(self.config.device)
            model.eval()
            ip = IndicProcessor(inference=True)
            self._models[direction] = (tokenizer, model, ip)
            return self._models[direction]
        except Exception:
            self._unavailable_directions.add(direction)
            return None

    def translate(
        self,
        text: str,
        source_lang: str,
        target_lang: str,
        protected_tokens: Optional[Dict[str, ProtectedToken]] = None,
        show_english_terms_in_brackets: Optional[bool] = None,
    ) -> TranslationResult:
        """Translate text between 'en' and 'ta', restoring protected glossary terms."""
        start = time.perf_counter()
        protected_tokens = protected_tokens or {}
        show_brackets = (
            self.config.show_english_terms_in_brackets
            if show_english_terms_in_brackets is None
            else show_english_terms_in_brackets
        )

        if not text.strip() or source_lang == target_lang:
            restored = self.preprocessor.restore_tokens(
                text, protected_tokens, target_lang, show_brackets
            )
            return TranslationResult(
                source_text=text,
                translated_text=restored,
                source_language=source_lang,
                target_language=target_lang,
                backend_used="identity",
                latency_sec=round(time.perf_counter() - start, 4),
            )

        direction = f"{source_lang}-{target_lang}"
        bundle = self._load_direction(direction)

        if bundle is not None:
            import torch

            tokenizer, model, ip = bundle
            src_tag = self.LANG_TAGS[source_lang]
            tgt_tag = self.LANG_TAGS[target_lang]

            batch = ip.preprocess_batch([text], src_lang=src_tag, tgt_lang=tgt_tag)
            inputs = tokenizer(
                batch,
                truncation=True,
                padding="longest",
                return_tensors="pt",
                return_attention_mask=True,
            ).to(self.config.device)

            with torch.no_grad():
                generated = model.generate(
                    **inputs,
                    use_cache=True,
                    min_length=0,
                    max_length=256,
                    num_beams=5,
                    num_return_sequences=1,
                )

            with tokenizer.as_target_tokenizer():
                decoded = tokenizer.batch_decode(
                    generated.detach().cpu().tolist(),
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=True,
                )
            raw_translation = ip.postprocess_batch(decoded, lang=tgt_tag)[0]
            backend = "indictrans2"
        else:
            # Lightweight placeholder fallback when IndicTrans2 is not loaded locally
            raw_translation = text
            backend = "glossary-only-fallback"

        final_translation = self.preprocessor.restore_tokens(
            raw_translation,
            protected_tokens,
            target_language=target_lang,
            show_english_in_brackets=show_brackets,
        )

        return TranslationResult(
            source_text=text,
            translated_text=final_translation,
            source_language=source_lang,
            target_language=target_lang,
            backend_used=backend,
            latency_sec=round(time.perf_counter() - start, 4),
        )
