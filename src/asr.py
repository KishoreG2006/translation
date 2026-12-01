"""Speech recognition module (Whisper local/cloud + Groq free API fallback)."""

from dataclasses import dataclass
import os
import time
from typing import Optional

from src.config import PipelineConfig


@dataclass
class ASRResult:
    """Output returned by the speech recognition stage."""

    text: str
    detected_language: str
    latency_sec: float
    backend_used: str


class SpeechRecognizer:
    """Transcribes speech to text using Whisper or Groq's Whisper API."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self._model = None
        self._backend: Optional[str] = None

    def _resolve_backend(self) -> str:
        if self._backend is not None:
            return self._backend

        pref = self.config.whisper_backend
        if pref == "groq" or (pref == "auto" and self.config.groq_api_key):
            self._backend = "groq"
            return self._backend

        if not self.config.load_heavy_models:
            self._backend = "disabled"
            return self._backend

        for name, module_name in [
            ("faster-whisper", "faster_whisper"),
            ("openai-whisper", "whisper"),
            ("transformers", "transformers"),
        ]:
            if pref in ("auto", name):
                try:
                    __import__(module_name)
                    self._backend = name
                    return self._backend
                except ImportError:
                    continue

        self._backend = "unavailable"
        return self._backend

    def _load_local_model(self, backend: str):
        if self._model is not None:
            return self._model

        if backend == "faster-whisper":
            from faster_whisper import WhisperModel
            compute_type = "float16" if self.config.device == "cuda" else "int8"
            self._model = WhisperModel(
                self.config.whisper_model_size,
                device=self.config.device,
                compute_type=compute_type,
            )
        elif backend == "openai-whisper":
            import whisper
            self._model = whisper.load_model(
                self.config.whisper_model_size,
                device=self.config.device,
            )
        elif backend == "transformers":
            from transformers import pipeline
            device_idx = 0 if self.config.device == "cuda" else -1
            model_id = f"openai/whisper-{self.config.whisper_model_size}"
            self._model = pipeline(
                "automatic-speech-recognition",
                model=model_id,
                device=device_idx,
            )
        return self._model

    def transcribe(
        self,
        audio_path: str,
        language_hint: Optional[str] = None,
        discard_audio_after: bool = False,
    ) -> ASRResult:
        """Transcribe an audio file (resampled to 16 kHz mono when needed).

        Args:
            audio_path: Path to recorded or uploaded audio file.
            language_hint: 'en', 'ta', or None/auto for automatic detection.
            discard_audio_after: If True, removes temporary audio file after transcription
                to adhere to privacy guidelines.
        """
        start = time.perf_counter()
        backend = self._resolve_backend()
        lang = None if language_hint in (None, "", "auto", "Auto") else language_hint.lower()
        if lang in ("english", "en"):
            lang = "en"
        elif lang in ("tamil", "ta", "tanglish"):
            lang = "ta" if lang == "tamil" else None

        text = ""
        detected_lang = lang or "en"

        try:
            if backend == "groq":
                from groq import Groq
                client = Groq(api_key=self.config.groq_api_key)
                with open(audio_path, "rb") as audio_file:
                    kwargs = {"file": (os.path.basename(audio_path), audio_file), "model": "whisper-large-v3"}
                    if lang:
                        kwargs["language"] = lang
                    resp = client.audio.transcriptions.create(**kwargs)
                text = (resp.text or "").strip()
            elif backend == "faster-whisper":
                model = self._load_local_model(backend)
                segments, info = model.transcribe(audio_path, language=lang, vad_filter=True)
                text = " ".join(seg.text.strip() for seg in segments).strip()
                detected_lang = info.language or detected_lang
            elif backend == "openai-whisper":
                model = self._load_local_model(backend)
                result = model.transcribe(audio_path, language=lang)
                text = result.get("text", "").strip()
                detected_lang = result.get("language", detected_lang)
            elif backend == "transformers":
                pipe = self._load_local_model(backend)
                gen_kwargs = {"language": lang} if lang else {}
                result = pipe(audio_path, generate_kwargs=gen_kwargs)
                text = result.get("text", "").strip()
            else:
                raise RuntimeError(
                    "No Whisper ASR backend available. Install 'faster-whisper'/'openai-whisper' "
                    "or set GROQ_API_KEY for free cloud Whisper inference."
                )
        finally:
            if discard_audio_after and audio_path and os.path.exists(audio_path):
                try:
                    os.remove(audio_path)
                except OSError:
                    pass

        latency = time.perf_counter() - start
        return ASRResult(
            text=text,
            detected_language=detected_lang,
            latency_sec=round(latency, 4),
            backend_used=backend,
        )
