"""English <-> Tamil machine translation module using IndicTrans2 with NLLB-200 fallback and glossary restoration."""

from dataclasses import dataclass
import logging
import re
import time
from typing import Dict, Optional, Tuple

from src.config import PipelineConfig
from src.preprocess import ProtectedToken, TextPreprocessor

logger = logging.getLogger(__name__)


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
    """Translates between English and Tamil using IndicTrans2 (or NLLB-200 fallback) + glossary."""

    LANG_TAGS = {"en": "eng_Latn", "ta": "tam_Taml"}
    SENTINEL_RE = re.compile(r"<(?:extra_id|exact_output)_\d+>", re.IGNORECASE)

    def __init__(self, config: PipelineConfig, preprocessor: TextPreprocessor):
        self.config = config
        self.preprocessor = preprocessor
        self._models: Dict[str, Tuple[str, object, object, Optional[object]]] = {}
        self._unavailable_directions = set()
        self.last_error: Optional[str] = None

    def _load_direction(self, direction: str) -> Optional[Tuple[str, object, object, Optional[object]]]:
        if direction in self._models:
            return self._models[direction]
        if direction in self._unavailable_directions or not self.config.load_heavy_models:
            return None

        model_name = (
            self.config.mt_en_ta_model if direction == "en-ta" else self.config.mt_ta_en_model
        )

        # 1. Try IndicTrans2 first
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            from IndicTransToolkit import IndicProcessor

            tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            model = AutoModelForSeq2SeqLM.from_pretrained(model_name, trust_remote_code=True)
            model = model.to(self.config.device)
            model.eval()
            ip = IndicProcessor(inference=True)
            self._models[direction] = ("indictrans2", tokenizer, model, ip)
            return self._models[direction]
        except Exception as exc:
            self.last_error = f"IndicTrans2 load failed ({model_name}): {exc}"
            logger.warning(self.last_error)

        # 2. Secondary neural MT fallback: NLLB-200 (native transformers, no trust_remote_code)
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            fb_name = self.config.mt_fallback_model
            tokenizer = AutoTokenizer.from_pretrained(fb_name)
            model = AutoModelForSeq2SeqLM.from_pretrained(fb_name).to(self.config.device)
            model.eval()
            self._models[direction] = ("nllb-200", tokenizer, model, None)
            return self._models[direction]
        except Exception as exc:
            self.last_error = f"{self.last_error} | NLLB fallback failed: {exc}"
            logger.warning(self.last_error)
            self._unavailable_directions.add(direction)
            return None

    def _run_model(
        self,
        bundle: Tuple[str, object, object, Optional[object]],
        text: str,
        source_lang: str,
        target_lang: str,
    ) -> Tuple[str, str]:
        import torch

        backend, tokenizer, model, ip = bundle
        src_tag = self.LANG_TAGS[source_lang]
        tgt_tag = self.LANG_TAGS[target_lang]

        if backend == "indictrans2" and ip is not None:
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

            decoded = tokenizer.batch_decode(
                generated.detach().cpu().tolist(),
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )
            return ip.postprocess_batch(decoded, lang=tgt_tag)[0], "indictrans2"

        # NLLB-200 native inference
        tokenizer.src_lang = src_tag
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(self.config.device)
        forced_bos_id = tokenizer.convert_tokens_to_ids(tgt_tag)
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                forced_bos_token_id=forced_bos_id,
                max_new_tokens=256,
                num_beams=4,
            )
        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)[0]
        return decoded.strip(), "nllb-200"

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
            try:
                raw_translation, backend = self._run_model(bundle, text, source_lang, target_lang)
            except Exception as exc:
                # Runtime generation failure (e.g. IndicTrans2 + newer transformers incompatibility) -> try NLLB fallback
                failed_backend = bundle[0]
                self.last_error = f"{failed_backend} inference failed: {exc}"
                logger.warning(self.last_error)
                if failed_backend == "indictrans2":
                    self._models.pop(direction, None)
                    try:
                        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
                        fb_name = self.config.mt_fallback_model
                        tokenizer = AutoTokenizer.from_pretrained(fb_name)
                        model = AutoModelForSeq2SeqLM.from_pretrained(fb_name).to(self.config.device)
                        model.eval()
                        self._models[direction] = ("nllb-200", tokenizer, model, None)
                        raw_translation, backend = self._run_model(
                            self._models[direction], text, source_lang, target_lang
                        )
                    except Exception as fb_exc:
                        self.last_error = f"{self.last_error} | NLLB runtime fallback failed: {fb_exc}"
                        self._unavailable_directions.add(direction)
                        raw_translation = text
                        backend = "glossary-only-fallback"
                else:
                    self._unavailable_directions.add(direction)
                    raw_translation = text
                    backend = "glossary-only-fallback"

            if self.SENTINEL_RE.search(raw_translation):
                raw_translation = self.SENTINEL_RE.sub("", raw_translation).strip()
            if not raw_translation.strip():
                raw_translation = text
                backend = f"{backend}->glossary-only-fallback"
        else:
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
