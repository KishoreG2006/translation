"""Text-to-Speech (TTS) module using neural Edge-TTS (zero GPU) with gTTS fallback."""

import asyncio
from dataclasses import dataclass
from pathlib import Path
import tempfile
import time
from typing import Optional

from src.config import PipelineConfig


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

    async def _synthesize_edge_async(self, text: str, voice: str, out_path: str) -> None:
        import edge_tts
        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(out_path)

    def synthesize(self, text: str, language: str = "ta", output_dir: Optional[str] = None) -> TTSResult:
        """Convert text into an MP3 file in Tamil ('ta') or English ('en')."""
        start = time.perf_counter()
        if not text.strip():
            return TTSResult(audio_path=None, backend_used="noop", latency_sec=0.0)

        target_dir = Path(output_dir) if output_dir else Path(tempfile.gettempdir())
        target_dir.mkdir(parents=True, exist_ok=True)
        out_path = str(target_dir / f"tts_{int(time.time() * 1000)}.mp3")

        voice = self.config.tts_ta_voice if language == "ta" else self.config.tts_en_voice

        # Try Edge-TTS first (high quality Microsoft neural voices)
        try:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None

            if loop and loop.is_running():
                # Safe execution when called inside Gradio / Jupyter async loops
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as pool:
                    pool.submit(
                        lambda: asyncio.run(self._synthesize_edge_async(text, voice, out_path))
                    ).result()
            else:
                asyncio.run(self._synthesize_edge_async(text, voice, out_path))

            return TTSResult(
                audio_path=out_path,
                backend_used="edge-tts",
                latency_sec=round(time.perf_counter() - start, 4),
            )
        except Exception:
            pass

        # Fallback to gTTS
        try:
            from gtts import gTTS
            tts = gTTS(text=text, lang="ta" if language == "ta" else "en")
            tts.save(out_path)
            return TTSResult(
                audio_path=out_path,
                backend_used="gtts",
                latency_sec=round(time.perf_counter() - start, 4),
            )
        except Exception:
            return TTSResult(
                audio_path=None,
                backend_used="unavailable",
                latency_sec=round(time.perf_counter() - start, 4),
            )
