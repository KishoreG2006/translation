"""Text-to-Speech (TTS) module using neural Edge-TTS (zero GPU) with gTTS and offline fallback."""

import asyncio
import concurrent.futures
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Optional

from src.config import PipelineConfig

logger = logging.getLogger(__name__)


@dataclass
class TTSResult:
    """Output returned by optional text-to-speech stage."""

    audio_path: Optional[str]
    backend_used: str
    latency_sec: float


class SpeechSynthesizer:
    """Generates natural Tamil or English speech without requiring a GPU."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.last_error: Optional[str] = None

    @staticmethod
    def _clean_for_speech(text: str) -> str:
        cleaned = text.replace("->", " to ")
        cleaned = re.sub(r"[`*_#<>|]", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    @staticmethod
    def _is_valid_audio(path: str) -> bool:
        return bool(path) and os.path.exists(path) and os.path.getsize(path) > 0

    async def _synthesize_edge_async(self, text: str, voice: str, out_path: str) -> None:
        import edge_tts
        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(out_path)

    def _run_edge_sync(self, text: str, voice: str, out_path: str) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(
                    lambda: asyncio.run(self._synthesize_edge_async(text, voice, out_path))
                ).result()
        else:
            asyncio.run(self._synthesize_edge_async(text, voice, out_path))

    def synthesize(self, text: str, language: str = "ta", output_dir: Optional[str] = None) -> TTSResult:
        """Convert text into an audio file in Tamil ('ta') or English ('en')."""
        start = time.perf_counter()
        self.last_error = None
        speakable = self._clean_for_speech(text)
        if not speakable:
            return TTSResult(audio_path=None, backend_used="noop", latency_sec=0.0)

        target_dir = Path(output_dir) if output_dir else Path(tempfile.gettempdir())
        target_dir.mkdir(parents=True, exist_ok=True)
        stamp = int(time.time() * 1000)
        mp3_path = str(target_dir / f"tts_{stamp}.mp3")
        wav_path = str(target_dir / f"tts_{stamp}.wav")

        voice = self.config.tts_ta_voice if language == "ta" else self.config.tts_en_voice
        errors = []

        # 1. Try Edge-TTS (Microsoft neural voices)
        try:
            self._run_edge_sync(speakable, voice, mp3_path)
            if self._is_valid_audio(mp3_path):
                return TTSResult(
                    audio_path=mp3_path,
                    backend_used="edge-tts",
                    latency_sec=round(time.perf_counter() - start, 4),
                )
            errors.append("edge-tts produced an empty audio file")
        except Exception as exc:
            errors.append(f"edge-tts: {exc}")
            logger.warning("edge-tts failed: %s", exc)

        # 2. Fallback to gTTS
        try:
            from gtts import gTTS
            tts = gTTS(text=speakable, lang="ta" if language == "ta" else "en")
            tts.save(mp3_path)
            if self._is_valid_audio(mp3_path):
                return TTSResult(
                    audio_path=mp3_path,
                    backend_used="gtts",
                    latency_sec=round(time.perf_counter() - start, 4),
                )
            errors.append("gTTS produced an empty audio file")
        except Exception as exc:
            errors.append(f"gTTS: {exc}")
            logger.warning("gTTS failed: %s", exc)

        # 3. Optional offline fallback via pyttsx3 (when available)
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.save_to_file(speakable, wav_path)
            engine.runAndWait()
            if self._is_valid_audio(wav_path):
                return TTSResult(
                    audio_path=wav_path,
                    backend_used="pyttsx3",
                    latency_sec=round(time.perf_counter() - start, 4),
                )
            errors.append("pyttsx3 produced an empty audio file")
        except Exception as exc:
            errors.append(f"pyttsx3: {exc}")

        self.last_error = " | ".join(errors)
        return TTSResult(
            audio_path=None,
            backend_used="unavailable",
            latency_sec=round(time.perf_counter() - start, 4),
        )
