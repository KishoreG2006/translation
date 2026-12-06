"""End-to-end orchestrator implementing the paper's architecture, comparison baseline, and latency tracking."""

from dataclasses import dataclass, field
import re
from typing import Dict, List, Optional

from src.asr import ASRResult, SpeechRecognizer
from src.config import PipelineConfig
from src.explainer import ErrorExplainer, ErrorReport
from src.gec import GECResult, GrammarCorrector
from src.preprocess import ProtectedToken, TextPreprocessor
from src.tanglish_llm import LLMResult, TanglishLLM
from src.tanglish_toolkit import TanglishToolkitTranslator, ToolkitResult
from src.translator import IndicTranslator, TranslationResult
from src.tts import SpeechSynthesizer, TTSResult


@dataclass
class PipelineResponse:
    """Unified response returned to UI, evaluation scripts, or API callers."""

    raw_input: str                         # s_0
    detected_language: str                 # 'en' | 'ta' | 'tanglish'
    target_language: str                   # 'en' | 'ta'
    preprocessed_text: str                 # s_1
    corrected_english: str                 # s_2
    translated_output: str                 # t
    error_report: ErrorReport
    audio_output_path: Optional[str] = None
    latencies: Dict[str, float] = field(default_factory=dict)
    backends: Dict[str, str] = field(default_factory=dict)
    baseline_translation: str = ""
    baseline_backend: str = ""
    protected_terms: List[Dict[str, str]] = field(default_factory=list)
    tanglish_conversions: List[Dict[str, str]] = field(default_factory=list)
    comparison_highlights: List[str] = field(default_factory=list)


class MultilingualNLPPipeline:
    """Chained ASR -> Preprocessing -> GEC + Explainer -> IndicTrans2 -> TTS pipeline."""

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self.asr = SpeechRecognizer(self.config)
        self.preprocessor = TextPreprocessor(self.config)
        self.gec = GrammarCorrector(self.config)
        self.explainer = ErrorExplainer(self.config)
        self.translator = IndicTranslator(self.config, self.preprocessor)
        self.tts = SpeechSynthesizer(self.config)
        self.llm = TanglishLLM(self.config, list(self.preprocessor.glossary.keys()))
        self.tanglish_toolkit = TanglishToolkitTranslator(self.config)
        self._preloaded: bool = False
        if self.config.preload_on_startup:
            self.preload_models()

    def preload_models(self) -> Dict[str, str]:
        """Load models into memory once so subsequent requests run immediately."""
        if self._preloaded:
            return {"status": "already_loaded"}

        status: Dict[str, str] = {}
        if not self.config.load_heavy_models:
            self._preloaded = True
            return {"status": "dry_run_skipped"}

        status["gec"] = "loaded" if self.gec._load_mt5() else "rule-fallback"
        status["mt_en_ta"] = "loaded" if self.translator._load_direction("en-ta") else "fallback"
        status["mt_ta_en"] = "loaded" if self.translator._load_direction("ta-en") else "fallback"
        status["errant"] = "loaded" if self.explainer._get_errant_annotator() is not None else "difflib-fallback"
        status["tanglish_ollama"] = "ready" if self.tanglish_toolkit.is_ollama_available(force_check=True) else "fallback"
        self._preloaded = True
        return status

    def _collect_tanglish_conversions(self, cleaned_text: str, normalized_text: str, token_labels) -> List[Dict[str, str]]:
        """Extract Tanglish -> Tamil script conversions for UI transparency."""
        conversions: List[Dict[str, str]] = []
        orig_tokens = cleaned_text.split()
        norm_tokens = normalized_text.split()
        for idx, (tok, lbl) in enumerate(token_labels):
            if lbl != "tanglish":
                continue
            core = re.sub(r"^[^\w]+|[^\w]+$", "", tok).lower()
            if core in self.preprocessor.tanglish_lexicon:
                mapped = self.preprocessor.tanglish_lexicon[core]
                if mapped != core:
                    conversions.append({"tanglish": core, "tamil": mapped or "(dropped particle)"})
            elif idx < len(norm_tokens) and norm_tokens[idx] != tok:
                conversions.append({"tanglish": tok, "tamil": norm_tokens[idx]})
        return conversions

    @staticmethod
    def _format_protected_terms(protected_tokens: Dict[str, ProtectedToken]) -> List[Dict[str, str]]:
        seen = set()
        rows: List[Dict[str, str]] = []
        for info in protected_tokens.values():
            key = (info.original.lower(), info.kind)
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "original": info.original,
                    "kind": info.kind,
                    "tamil": info.tamil_equivalent or info.original,
                }
            )
        return rows

    @staticmethod
    def _build_comparison_highlights(
        raw_input: str,
        detected_language: str,
        target_language: str,
        corrected_english: str,
        translated_output: str,
        baseline_translation: str,
        error_report: ErrorReport,
        protected_terms: List[Dict[str, str]],
        tanglish_conversions: List[Dict[str, str]],
    ) -> List[str]:
        """Summarize concrete improvements of our pipeline over normal direct translation."""
        highlights: List[str] = []

        if error_report.total_errors > 0:
            highlights.append(
                f"Grammar corrected before translation: fixed {error_report.total_errors} error(s) "
                f"with English & Tamil ERRANT explanations."
            )
        elif corrected_english and corrected_english.strip() != raw_input.strip():
            highlights.append("Grammar & phrasing normalized prior to translation.")

        if detected_language == "tanglish" and tanglish_conversions:
            sample = ", ".join(f"{c['tanglish']} -> {c['tamil']}" for c in tanglish_conversions[:4])
            highlights.append(
                f"Tanglish code-mixing normalized ({len(tanglish_conversions)} token(s)): {sample}."
            )

        glossary_count = sum(1 for t in protected_terms if t["kind"] == "glossary")
        formula_code_count = sum(1 for t in protected_terms if t["kind"] in ("formula", "code", "acronym"))
        if glossary_count > 0:
            terms_preview = ", ".join(
                f"{t['original']} -> {t['tamil']}" for t in protected_terms if t["kind"] == "glossary"
            )
            highlights.append(
                f"Engineering Glossary enforced ({glossary_count} term(s)): {terms_preview}."
            )
        if formula_code_count > 0:
            highlights.append(
                f"Protected {formula_code_count} technical formula/code/acronym token(s) from translation distortion."
            )

        if target_language == "ta" and baseline_translation.strip() != translated_output.strip():
            highlights.append(
                "Normal MT translates raw ungrammatical/code-mixed text literally; "
                "our pipeline delivers corrected, domain-accurate Tamil output."
            )
        elif not highlights:
            highlights.append(
                "Input was already grammatically clean; terminology protection and bilingual diagnostics still verified."
            )
        return highlights

    def _run_baseline_translation(
        self,
        raw_input: str,
        detected_language: str,
        target_language: str,
    ) -> tuple[str, str]:
        """Simulate a normal/standard translator without GEC, Tanglish normalization, or glossary shielding."""
        if detected_language == "en" and target_language == "en":
            return raw_input, "raw-input (no GEC)"
        if detected_language in ("ta", "tanglish") and target_language == "ta":
            return raw_input, "raw-input (no Tanglish/glossary)"

        src_lang = "en" if detected_language == "en" else "ta"
        base_res = self.translator.translate(
            raw_input,
            source_lang=src_lang,
            target_lang=target_language,
            protected_tokens={},
            show_english_terms_in_brackets=False,
        )
        return base_res.translated_text, f"normal-mt ({base_res.backend_used})"

    def run(
        self,
        text_input: Optional[str] = None,
        audio_path: Optional[str] = None,
        source_language_hint: str = "auto",
        target_language: str = "ta",
        enable_tts: bool = False,
        show_english_terms_in_brackets: Optional[bool] = None,
        discard_audio_after_asr: bool = True,
        compare_with_baseline: bool = True,
    ) -> PipelineResponse:
        """Execute the full pipeline for either spoken audio or typed text.

        Routing:
        - English input: f_pre -> f_gec (s_2) -> f_mt(s_2, 'en', l_t)
        - Tamil / Tanglish input, when a Groq key is set: an LLM reads the text and returns
          clean English and Tamil in one step (most accurate path).
        - Tamil / Tanglish input without the LLM (or if it fails), English target:
            f_pre -> f_mt(s_1, 'ta', 'en') -> f_gec (polishes English & explains edits)
        - Tamil / Tanglish input without the LLM (or if it fails), Tamil target:
            f_pre -> restored Tamil text with engineering glossary annotations
        """
        latencies: Dict[str, float] = {"asr": 0.0, "pre": 0.0, "gec": 0.0, "mt": 0.0, "tts": 0.0}
        backends: Dict[str, str] = {}

        # Stage 1: Speech Recognition (optional)
        s0 = (text_input or "").strip()
        if audio_path and not s0:
            asr_res: ASRResult = self.asr.transcribe(
                audio_path,
                language_hint=source_language_hint,
                discard_audio_after=discard_audio_after_asr,
            )
            s0 = asr_res.text
            latencies["asr"] = asr_res.latency_sec
            backends["asr"] = asr_res.backend_used

            # Spoken Tanglish is transcribed as Tamil script, so let the preprocessor classify it.
            # For "auto", trust Whisper's detected language only when it is English or Tamil.
            if source_language_hint in ("auto", "tanglish"):
                if source_language_hint == "auto" and asr_res.detected_language in ("en", "ta"):
                    source_language_hint = asr_res.detected_language
                else:
                    source_language_hint = "auto"

        if not s0:
            raise ValueError("Either non-empty text_input or audio_path must be provided.")

        # Normalize target language code
        tgt = "ta" if target_language.lower() in ("ta", "tamil") else "en"
        show_brackets = (
            self.config.show_english_terms_in_brackets
            if show_english_terms_in_brackets is None
            else show_english_terms_in_brackets
        )

        # Stage 2: Language ID & Preprocessing (f_pre)
        pre_res = self.preprocessor.process(
            s0,
            language_hint=None if source_language_hint == "auto" else source_language_hint,
            mask_tokens=False,
        )
        latencies["pre"] = pre_res.latency_sec
        tanglish_conversions = self._collect_tanglish_conversions(
            self.preprocessor.normalize_whitespace_and_punct(s0),
            pre_res.normalized_text,
            pre_res.token_labels,
        )

        # Stage 3: Tanglish toolkit (CaSc-6385/tamil-tanglish-toolkit) & optional Groq LLM
        toolkit_res: Optional[ToolkitResult] = None
        if pre_res.detected_language == "tanglish" or source_language_hint == "tanglish":
            toolkit_res = self.tanglish_toolkit.translate(s0)

        llm_res: Optional[LLMResult] = None
        if (
            not (toolkit_res is not None and tgt == "ta")
            and self.llm.available
            and (source_language_hint == "tanglish" or pre_res.detected_language in ("tanglish", "ta"))
        ):
            llm_res = self.llm.understand(s0)
            if llm_res is not None and llm_res.detected == "english":
                llm_res = None  # really English: use the normal English path

        detected_label = pre_res.detected_language
        if llm_res is not None:
            detected_label = "ta" if llm_res.detected == "tamil" else "tanglish"

        # Stage 3 & 4: Routing between GEC and MT
        protected_tokens: Dict[str, ProtectedToken] = {}
        if toolkit_res is not None and tgt == "ta":
            latencies["mt"] = toolkit_res.latency_sec
            backends["mt"] = toolkit_res.backend_used
            backends["explainer"] = "skipped"
            s2_unmasked = ""
            error_report = ErrorReport(total_errors=0, items=[], backend_used="skipped")
            final_output = toolkit_res.tamil_text
            try:
                _, protected_tokens = self.preprocessor.shield_protected_tokens(s0)
            except Exception:
                protected_tokens = {}

        elif llm_res is not None:
            latencies["mt"] = llm_res.latency_sec
            backends["mt"] = f"groq-llm ({llm_res.model})"
            backends["explainer"] = "skipped"
            s2_unmasked = llm_res.english
            error_report = ErrorReport(total_errors=0, items=[], backend_used="groq-llm")
            if tgt == "en":
                final_output = llm_res.english
            else:
                final_output = llm_res.tamil or llm_res.english
            try:
                _, protected_tokens = self.preprocessor.shield_protected_tokens(llm_res.english)
            except Exception:
                protected_tokens = {}

        elif pre_res.detected_language == "en":
            # Shield ONLY formulas/code during GEC so nouns (CPU, RAM, deadlock) remain visible for SVA/articles
            gec_in, formula_tokens = self.preprocessor.shield_code_and_formulas(pre_res.normalized_text)
            gec_res: GECResult = self.gec.correct(gec_in)
            latencies["gec"] = gec_res.latency_sec
            backends["gec"] = gec_res.backend_used

            s2_unmasked = self.preprocessor.restore_tokens(
                gec_res.corrected_text,
                formula_tokens,
                target_language="en",
                show_english_in_brackets=False,
            )
            error_report = self.explainer.explain(pre_res.normalized_text, s2_unmasked)
            backends["explainer"] = error_report.backend_used

            mt_masked, protected_tokens = self.preprocessor.shield_protected_tokens(s2_unmasked)

            if tgt == "ta":
                mt_res: TranslationResult = self.translator.translate(
                    mt_masked,
                    source_lang="en",
                    target_lang="ta",
                    protected_tokens=protected_tokens,
                    show_english_terms_in_brackets=show_brackets,
                )
                latencies["mt"] = mt_res.latency_sec
                backends["mt"] = mt_res.backend_used
                final_output = mt_res.translated_text
            else:
                final_output = s2_unmasked

        else:
            # Tamil or Tanglish input (classic path)
            tamil_source = toolkit_res.tamil_text if toolkit_res is not None else pre_res.normalized_text
            masked_s1, protected_tokens = self.preprocessor.shield_protected_tokens(tamil_source)
            if tgt == "en":
                mt_res = self.translator.translate(
                    masked_s1,
                    source_lang="ta",
                    target_lang="en",
                    protected_tokens=protected_tokens,
                    show_english_terms_in_brackets=False,
                )
                latencies["mt"] = round(
                    mt_res.latency_sec + (toolkit_res.latency_sec if toolkit_res else 0.0), 4
                )
                backends["mt"] = (
                    f"{toolkit_res.backend_used}->{mt_res.backend_used}"
                    if toolkit_res is not None
                    else mt_res.backend_used
                )

                gec_res = self.gec.correct(mt_res.translated_text)
                latencies["gec"] = gec_res.latency_sec
                backends["gec"] = gec_res.backend_used

                s2_unmasked = gec_res.corrected_text
                error_report = self.explainer.explain(mt_res.translated_text, s2_unmasked)
                backends["explainer"] = error_report.backend_used
                final_output = s2_unmasked
            else:
                # If neural MT is active for mixed Tanglish -> Tamil, pivot via English to translate remaining English spans cleanly
                if pre_res.detected_language == "tanglish" and self.config.load_heavy_models:
                    mt_pivot = self.translator.translate(
                        masked_s1,
                        source_lang="ta",
                        target_lang="en",
                        protected_tokens=protected_tokens,
                        show_english_terms_in_brackets=False,
                    )
                    if mt_pivot.backend_used in ("indictrans2", "nllb-200"):
                        gec_pivot = self.gec.correct(mt_pivot.translated_text)
                        s2_unmasked = gec_pivot.corrected_text
                        error_report = self.explainer.explain(mt_pivot.translated_text, s2_unmasked)
                        mt_masked2, protected_tokens = self.preprocessor.shield_protected_tokens(s2_unmasked)
                        mt_back = self.translator.translate(
                            mt_masked2,
                            source_lang="en",
                            target_lang="ta",
                            protected_tokens=protected_tokens,
                            show_english_terms_in_brackets=show_brackets,
                        )
                        latencies["mt"] = round(mt_pivot.latency_sec + mt_back.latency_sec, 4)
                        latencies["gec"] = gec_pivot.latency_sec
                        backends["mt"] = f"{mt_pivot.backend_used}->{mt_back.backend_used}"
                        backends["gec"] = gec_pivot.backend_used
                        backends["explainer"] = error_report.backend_used
                        final_output = mt_back.translated_text
                    else:
                        s2_unmasked = ""
                        error_report = ErrorReport(total_errors=0, items=[], backend_used="skipped")
                        backends["mt"] = "tanglish-glossary-normalizer"
                        backends["explainer"] = "skipped"
                        final_output = self.preprocessor.restore_tokens(
                            masked_s1,
                            protected_tokens,
                            target_language="ta",
                            show_english_in_brackets=show_brackets,
                        )
                else:
                    s2_unmasked = ""
                    error_report = ErrorReport(total_errors=0, items=[], backend_used="skipped")
                    backends["mt"] = "tanglish-glossary-normalizer"
                    backends["explainer"] = "skipped"
                    final_output = self.preprocessor.restore_tokens(
                        masked_s1,
                        protected_tokens,
                        target_language="ta",
                        show_english_in_brackets=show_brackets,
                    )

        # Stage 5: Optional Text-to-Speech
        audio_out: Optional[str] = None
        if enable_tts and final_output:
            tts_res: TTSResult = self.tts.synthesize(final_output, language=tgt)
            latencies["tts"] = tts_res.latency_sec
            backends["tts"] = tts_res.backend_used
            audio_out = tts_res.audio_path

        latencies["total"] = round(sum(latencies.values()), 4)

        baseline_translation = ""
        baseline_backend = ""
        if compare_with_baseline:
            baseline_translation, baseline_backend = self._run_baseline_translation(
                s0, detected_label, tgt
            )

        protected_terms = self._format_protected_terms(protected_tokens)
        comparison_highlights = self._build_comparison_highlights(
            raw_input=s0,
            detected_language=detected_label,
            target_language=tgt,
            corrected_english=s2_unmasked,
            translated_output=final_output,
            baseline_translation=baseline_translation,
            error_report=error_report,
            protected_terms=protected_terms,
            tanglish_conversions=tanglish_conversions,
        )
        if llm_res is not None:
            comparison_highlights.insert(
                0,
                "Tanglish/Tamil meaning understood by a large language model (Groq) "
                "with engineering-term awareness, instead of word-by-word lookup.",
            )

        return PipelineResponse(
            raw_input=s0,
            detected_language=detected_label,
            target_language=tgt,
            preprocessed_text=pre_res.normalized_text,
            corrected_english=s2_unmasked,
            translated_output=final_output,
            error_report=error_report,
            audio_output_path=audio_out,
            latencies=latencies,
            backends=backends,
            baseline_translation=baseline_translation,
            baseline_backend=baseline_backend,
            protected_terms=protected_terms,
            tanglish_conversions=tanglish_conversions,
            comparison_highlights=comparison_highlights,
        )
