"""End-to-end orchestrator implementing the paper's architecture and latency tracking."""

from dataclasses import dataclass, field
from typing import Dict, Optional

from src.asr import ASRResult, SpeechRecognizer
from src.config import PipelineConfig
from src.explainer import ErrorExplainer, ErrorReport
from src.gec import GECResult, GrammarCorrector
from src.preprocess import PreprocessResult, TextPreprocessor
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

    def run(
        self,
        text_input: Optional[str] = None,
        audio_path: Optional[str] = None,
        source_language_hint: str = "auto",
        target_language: str = "ta",
        enable_tts: bool = False,
        show_english_terms_in_brackets: Optional[bool] = None,
        discard_audio_after_asr: bool = True,
    ) -> PipelineResponse:
        """Execute the full pipeline for either spoken audio or typed text.

        Routing follows Section IV-A of the paper:
        - English input: f_pre -> f_gec (s_2) -> f_mt(s_2, 'en', l_t)
        - Tamil / Tanglish input with English target:
            f_pre -> f_mt(s_1, 'ta', 'en') -> f_gec (polishes English & explains edits)
        - Tamil / Tanglish input with Tamil target:
            f_pre -> restored Tamil text (plus English intermediate if available)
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
            if source_language_hint == "auto":
                source_language_hint = asr_res.detected_language

        if not s0:
            raise ValueError("Either non-empty text_input or audio_path must be provided.")

        # Normalize target language code
        tgt = "ta" if target_language.lower() in ("ta", "tamil") else "en"

        # Stage 2: Language ID & Preprocessing (f_pre)
        pre_res: PreprocessResult = self.preprocessor.process(
            s0,
            language_hint=None if source_language_hint == "auto" else source_language_hint,
            mask_tokens=True,
        )
        latencies["pre"] = pre_res.latency_sec

        # Stage 3 & 4: Routing between GEC and MT
        if pre_res.detected_language == "en":
            # Correct English grammar BEFORE translating (Section III & IV-A)
            gec_masked: GECResult = self.gec.correct(pre_res.masked_text)
            latencies["gec"] = gec_masked.latency_sec
            backends["gec"] = gec_masked.backend_used

            s2_unmasked = self.preprocessor.restore_tokens(
                gec_masked.corrected_text,
                pre_res.protected_tokens,
                target_language="en",
                show_english_in_brackets=False,
            )
            error_report = self.explainer.explain(pre_res.normalized_text, s2_unmasked)
            backends["explainer"] = error_report.backend_used

            if tgt == "ta":
                mt_res: TranslationResult = self.translator.translate(
                    gec_masked.corrected_text,
                    source_lang="en",
                    target_lang="ta",
                    protected_tokens=pre_res.protected_tokens,
                    show_english_terms_in_brackets=show_english_terms_in_brackets,
                )
                latencies["mt"] = mt_res.latency_sec
                backends["mt"] = mt_res.backend_used
                final_output = mt_res.translated_text
            else:
                final_output = s2_unmasked

        else:
            # Tamil or Tanglish input
            if tgt == "en":
                # Translate to English first, then run GEC so student sees corrected English
                mt_res = self.translator.translate(
                    pre_res.masked_text,
                    source_lang="ta",
                    target_lang="en",
                    protected_tokens=pre_res.protected_tokens,
                    show_english_terms_in_brackets=False,
                )
                latencies["mt"] = mt_res.latency_sec
                backends["mt"] = mt_res.backend_used

                gec_res = self.gec.correct(mt_res.translated_text)
                latencies["gec"] = gec_res.latency_sec
                backends["gec"] = gec_res.backend_used

                s2_unmasked = gec_res.corrected_text
                error_report = self.explainer.explain(mt_res.translated_text, s2_unmasked)
                backends["explainer"] = error_report.backend_used
                final_output = s2_unmasked
            else:
                # Tamil/Tanglish -> Normalized Tamil output
                s2_unmasked = ""
                error_report = ErrorReport(total_errors=0, items=[], backend_used="skipped")
                final_output = self.preprocessor.restore_tokens(
                    pre_res.masked_text,
                    pre_res.protected_tokens,
                    target_language="ta",
                    show_english_in_brackets=True,
                )

        # Stage 5: Optional Text-to-Speech
        audio_out: Optional[str] = None
        if enable_tts and final_output:
            tts_res: TTSResult = self.tts.synthesize(final_output, language=tgt)
            latencies["tts"] = tts_res.latency_sec
            backends["tts"] = tts_res.backend_used
            audio_out = tts_res.audio_path

        latencies["total"] = round(sum(latencies.values()), 4)

        return PipelineResponse(
            raw_input=s0,
            detected_language=pre_res.detected_language,
            target_language=tgt,
            preprocessed_text=pre_res.normalized_text,
            corrected_english=s2_unmasked,
            translated_output=final_output,
            error_report=error_report,
            audio_output_path=audio_out,
            latencies=latencies,
            backends=backends,
        )
