"""Speech recognition module (Groq Whisper + local faster-whisper / openai-whisper / transformers fallback)."""

from dataclasses import dataclass
import logging
import os
import time
from typing import List, Optional, Tuple

from src.config import PipelineConfig

logger = logging.getLogger(__name__)

# Prompt that biases Whisper toward Tamil sentences containing English engineering words.
TAMIL_PROMPT = (
    "இது ஒரு engineering வகுப்பு உரையாடல். "
    "program, array, compiler, algorithm, circuit, voltage, "
    "resistance, CPU, RAM, deadlock, data structure போன்ற வார்த்தைகள் வரும்."
)

# Groq's verbose_json returns full language names; map them to ISO codes.
LANG_NAME_TO_CODE = {
    "tamil": "ta",
    "english": "en",
    "ta": "ta",
    "en": "en",
}


@dataclass
class ASRResult:
    """Output returned by the speech recognition stage."""

    text: str
    detected_language: str
    latency_sec: float
    backend_used: str


class SpeechRecognizer:
    """Transcribes speech to text using Whisper (with automatic multi-backend fallback)."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self._models: dict = {}
        self.last_error: Optional[str] = None

    def _candidate_backends(self) -> List[str]:
        pref = self.config.whisper_backend
        candidates: List[str] = []

        if pref == "groq" or (pref == "auto" and self.config.groq_api_key):
            candidates.append("groq")

        if not self.config.load_heavy_models:
            return candidates

        local_order = ["faster-whisper", "openai-whisper", "transformers"]
        for name in local_order:
            if pref in ("auto", name) and name not in candidates:
                candidates.append(name)

        # If user explicitly picked one local backend, still keep others as safety fallbacks
        if pref in local_order:
            for name in local_order:
                if name not in candidates:
                    candidates.append(name)

        return candidates

    @staticmethod
    def _load_audio_16k_mono(audio_path: str):
        """Decode audio to 16 kHz mono float32 numpy array without requiring system ffmpeg when possible."""
        import numpy as np

        # 1. Try soundfile (fast, zero-ffmpeg for WAV/FLAC/OGG)
        try:
            import soundfile as sf

            data, sr = sf.read(audio_path, dtype="float32", always_2d=False)
            if getattr(data, "ndim", 1) > 1:
                data = np.mean(data, axis=1)
            if sr != 16000:
                try:
                    import librosa
                    data = librosa.resample(data, orig_sr=sr, target_sr=16000)
                except Exception:
                    # Simple linear resampling fallback if librosa is unavailable
                    ratio = 16000 / float(sr)
                    new_len = max(1, int(round(len(data) * ratio)))
                    x_old = np.linspace(0, 1, num=len(data), endpoint=False)
                    x_new = np.linspace(0, 1, num=new_len, endpoint=False)
                    data = np.interp(x_new, x_old, data).astype(np.float32)
            return data.astype(np.float32), 16000
        except Exception:
            pass

        # 2. Try librosa (handles mp3/m4a/webm when audioread/ffmpeg is present)
        try:
            import librosa
            data, _ = librosa.load(audio_path, sr=16000, mono=True)
            return data.astype(np.float32), 16000
        except Exception:
            return None, None

    def _get_faster_whisper(self, device: str):
        key = f"faster-whisper:{device}"
        if key not in self._models:
            from faster_whisper import WhisperModel
            compute_type = "float16" if device == "cuda" else "int8"
            self._models[key] = WhisperModel(
                self.config.whisper_model_size,
                device=device,
                compute_type=compute_type,
            )
        return self._models[key]

    def _get_openai_whisper(self):
        if "openai-whisper" not in self._models:
            import whisper
            self._models["openai-whisper"] = whisper.load_model(
                self.config.whisper_model_size,
                device=self.config.device,
            )
        return self._models["openai-whisper"]

    def _get_transformers_pipe(self):
        if "transformers" not in self._models:
            from transformers import pipeline
            device_idx = 0 if self.config.device == "cuda" else -1
            model_id = f"openai/whisper-{self.config.whisper_model_size}"
            self._models["transformers"] = pipeline(
                "automatic-speech-recognition",
                model=model_id,
                device=device_idx,
            )
        return self._models["transformers"]

    def _faster_whisper_transcribe(self, model, audio_path: str, lang: Optional[str]) -> Tuple[str, str]:
        segments, info = model.transcribe(
            audio_path,
            language=lang,
            vad_filter=True,
            beam_size=5,
            temperature=0.0,
            condition_on_previous_text=False,
            initial_prompt=TAMIL_PROMPT if lang == "ta" else None,
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        detected = LANG_NAME_TO_CODE.get(
            str(getattr(info, "language", None) or lang or "en").lower(),
            str(getattr(info, "language", None) or lang or "en").lower(),
        )
        return text, detected

    def _run_backend(
        self,
        backend: str,
        audio_path: str,
        lang: Optional[str],
    ) -> Tuple[str, str]:
        if backend == "groq":
            from groq import Groq

            client = Groq(api_key=self.config.groq_api_key)
            with open(audio_path, "rb") as audio_file:
                audio_bytes = audio_file.read()
            kwargs = {
                "file": (os.path.basename(audio_path), audio_bytes),
                "model": "whisper-large-v3",
                "temperature": 0.0,
                "response_format": "verbose_json",
            }
            if lang:
                kwargs["language"] = lang
            if lang == "ta":
                kwargs["prompt"] = TAMIL_PROMPT
            resp = client.audio.transcriptions.create(**kwargs)
            raw_detected = str(getattr(resp, "language", None) or lang or "en").lower()
            detected = LANG_NAME_TO_CODE.get(raw_detected, raw_detected)
            return (resp.text or "").strip(), detected

        if backend == "faster-whisper":
            # Try configured device first; if CUDA/cuDNN fails on Colab, retry on CPU int8
            try:
                model = self._get_faster_whisper(self.config.device)
                return self._faster_whisper_transcribe(model, audio_path, lang)
            except Exception as cuda_exc:
                if self.config.device != "cpu":
                    logger.warning(
                        "faster-whisper failed on %s (%s); retrying on CPU.",
                        self.config.device,
                        cuda_exc,
                    )
                    model = self._get_faster_whisper("cpu")
                    return self._faster_whisper_transcribe(model, audio_path, lang)
                raise

        if backend == "openai-whisper":
            model = self._get_openai_whisper()
            audio_arr, _ = self._load_audio_16k_mono(audio_path)
            audio_input = audio_arr if audio_arr is not None else audio_path
            result = model.transcribe(
                audio_input,
                language=lang,
                temperature=0.0,
                beam_size=5,
                condition_on_previous_text=False,
                initial_prompt=TAMIL_PROMPT if lang == "ta" else None,
                fp16=(self.config.device == "cuda"),
            )
            raw_detected = str(result.get("language", lang or "en")).lower()
            return result.get("text", "").strip(), LANG_NAME_TO_CODE.get(raw_detected, raw_detected)

        if backend == "transformers":
            pipe = self._get_transformers_pipe()
            audio_arr, sr = self._load_audio_16k_mono(audio_path)
            pipe_input = {"array": audio_arr, "sampling_rate": sr} if audio_arr is not None else audio_path
            gen_kwargs = {"task": "transcribe"}
            if lang:
                gen_kwargs["language"] = lang
            result = pipe(pipe_input, generate_kwargs=gen_kwargs)
            return result.get("text", "").strip(), (lang or "en")

        raise RuntimeError(f"Unsupported ASR backend: {backend}")

    def transcribe(
        self,
        audio_path: str,
        language_hint: Optional[str] = None,
        discard_audio_after: bool = False,
    ) -> ASRResult:
        """Transcribe an audio file (resampled to 16 kHz mono when needed)."""
        start = time.perf_counter()
        if not audio_path or not os.path.exists(audio_path):
            raise FileNotFoundError(
                "Audio file not found or already cleared. Please record or upload the audio again."
            )

        raw_lang = None if language_hint in (None, "", "auto", "Auto") else language_hint.lower()
        lang: Optional[str] = None
        if raw_lang in ("english", "en"):
            lang = "en"
        elif raw_lang in ("tamil", "ta", "tanglish"):
            # Tanglish speech is transcribed as Tamil (English words kept where possible).
            # Auto-detect is unreliable for code-mixed speech, so Tamil is forced.
            lang = "ta"

        candidates = self._candidate_backends()
        if not candidates:
            raise RuntimeError(
                "Voice input is disabled in dry-run mode (--dry-run) or no Whisper backend is configured. "
                "Run without --dry-run, or set GROQ_API_KEY for cloud Whisper ASR."
            )

        errors: List[str] = []
        text = ""
        detected_lang = lang or "en"
        used_backend = ""

        try:
            for backend in candidates:
                try:
                    text, detected_lang = self._run_backend(backend, audio_path, lang)
                    used_backend = backend
                    if text:
                        break
                except Exception as exc:
                    errors.append(f"{backend}: {exc}")
                    logger.warning("ASR backend '%s' failed: %s", backend, exc)

            if not used_backend:
                self.last_error = " | ".join(errors)
                raise RuntimeError(
                    "All Whisper ASR backends failed. "
                    "Install 'openai-whisper' / 'faster-whisper' (and ffmpeg) or set GROQ_API_KEY. "
                    f"Details: {self.last_error}"
                )

            if not text.strip():
                raise RuntimeError(
                    "No speech could be recognized from the audio. Please speak clearly or upload a clearer clip."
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
            backend_used=used_backend,
        )
