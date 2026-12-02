"""Speech recognition module (Groq Whisper + local faster-whisper / openai-whisper / transformers fallback)."""

from dataclasses import dataclass
import logging
import os
import time
from typing import List, Optional, Tuple

from src.config import PipelineConfig

logger = logging.getLogger(__name__)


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
                kwargs = {"file": (os.path.basename(audio_path), audio_file), "model": "whisper-large-v3"}
                if lang:
                    kwargs["language"] = lang
                resp = client.audio.transcriptions.create(**kwargs)
            return (resp.text or "").strip(), (lang or "en")

        if backend == "faster-whisper":
            # Try configured device first; if CUDA/cuDNN fails on Colab, retry on CPU int8
            try:
                model = self._get_faster_whisper(self.config.device)
                segments, info = model.transcribe(audio_path, language=lang, vad_filter=True)
                text = " ".join(seg.text.strip() for seg in segments).strip()
                return text, (getattr(info, "language", None) or lang or "en")
            except Exception as cuda_exc:
                if self.config.device != "cpu":
                    logger.warning("faster-whisper failed on %s (%s); retrying on CPU.", self.config.device, cuda_exc)
                    model = self._get_faster_whisper("cpu")
                    segments, info = model.transcribe(audio_path, language=lang, vad_filter=True)
                    text = " ".join(seg.text.strip() for seg in segments).strip()
                    return text, (getattr(info, "language", None) or lang or "en")
                raise

        if backend == "openai-whisper":
            model = self._get_openai_whisper()
            audio_arr, _ = self._load_audio_16k_mono(audio_path)
            audio_input = audio_arr if audio_arr is not None else audio_path
            result = model.transcribe(audio_input, language=lang)
            return result.get("text", "").strip(), result.get("language", lang or "en")

        if backend == "transformers":
            pipe = self._get_transformers_pipe()
            audio_arr, sr = self._load_audio_16k_mono(audio_path)
            pipe_input = {"array": audio_arr, "sampling_rate": sr} if audio_arr is not None else audio_path
            gen_kwargs = {"language": lang} if lang else {}
            result = pipe(pipe_input, generate_kwargs=gen_kwargs) if gen_kwargs else pipe(pipe_input)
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
        elif raw_lang in ("tamil", "ta"):
            lang = "ta"
        # For 'tanglish', keep lang=None so Whisper auto-detects code-switched speech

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
