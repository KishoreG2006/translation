"""Tanglish -> Tamil translation powered by CaSc-6385/tamil-tanglish-toolkit.

Integrates the meaning-based Tanglish-to-Tamil backends from:
https://github.com/CaSc-6385/tamil-tanglish-toolkit

Supports:
1. `ollama` (gemma2:2b / gemma2:9b) — meaning-based few-shot prompt, free & local.
2. `sarvam` (sarvam-translate via Ollama) — Indic-specialised local model.
3. `aksharamukha` — pure-Python rule-based fallback with code-switch tokenization.

If `tamil_edu_transliterate` (from the toolkit repo) is installed in the environment,
its classes are used directly; otherwise, the compatible built-in implementation is used.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
import re
import time
from typing import Dict, Optional
import urllib.request

from src.config import PipelineConfig

logger = logging.getLogger(__name__)

# Meaning-based instruction and few-shot prompt from CaSc-6385/tamil-tanglish-toolkit
_OLLAMA_INSTRUCTION = (
    "You read casual spoken Tamil written in the English alphabet (Tanglish) and "
    "rewrite it as correct, natural, written Tamil in Tamil script. The romanized "
    "spelling is informal and phonetic — interpret what the words MEAN, fix the "
    "spelling, join or split words correctly, and use proper Tamil grammar and verb "
    "tenses. Keep English engineering/technical terms (like CPU, RAM, Deadlock, "
    "Compiler, Algorithm, Program, Voltage, Circuit) in English script. "
    "ALWAYS reply in Tamil (தமிழ்) script — never Hindi, Korean or any other "
    "language. Keep the meaning EXACT: if the Tanglish is negative (endings like "
    "-la / -illa / -aadhu mean 'did not'), keep it negative; if it is positive, keep "
    "it positive — never flip it. Reply with ONLY the final Tamil sentence — no "
    "quotes, no notes."
)

_OLLAMA_FEWSHOT = (
    "Tanglish: nettru raathiri naan nalla thoonganaen\n"
    "Tamil: நேற்று இரவு நான் நன்றாக தூங்கினேன்.\n"
    "Tanglish: naan nethu saapdala\n"
    "Tamil: நான் நேற்று சாப்பிடவில்லை.\n"
    "Tanglish: Deadlock enna? Simple aa explain pannunga.\n"
    "Tamil: Deadlock என்றால் என்ன? எளிமையாக விளக்குங்கள்.\n"
    "Tanglish: Compiler epdi work aagum? Konjam sollunga.\n"
    "Tamil: Compiler எப்படி வேலை செய்யும்? கொஞ்சம் சொல்லுங்கள்.\n"
    "Tanglish: Indha circuit la voltage romba kammiya irukku.\n"
    "Tamil: இந்த circuit-இல் voltage மிகவும் குறைவாக உள்ளது.\n"
    "Tanglish: naan indha program ah run panna mudiyala\n"
    "Tamil: என்னால் இந்த program-ஐ run செய்ய முடியவில்லை.\n"
)


@dataclass
class ToolkitResult:
    """Output returned by the tamil-tanglish-toolkit translator."""

    source_text: str
    tamil_text: str
    backend_used: str
    latency_sec: float


def _clean_ollama_response(text: str) -> str:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1] if "\n" in cleaned else ""
    cleaned = cleaned.removesuffix("```").strip()
    for line in cleaned.splitlines():
        line = line.strip()
        if line:
            cleaned = line
            break
    else:
        cleaned = ""
    if cleaned.lower().startswith("tamil:"):
        cleaned = cleaned[len("tamil:"):].strip()
    return cleaned.strip('"').strip("'").strip()


class TanglishToolkitTranslator:
    """Translates Tanglish -> Tamil using CaSc-6385/tamil-tanglish-toolkit backends."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self._cache: Dict[str, ToolkitResult] = {}
        self._cache_file: Path = Path(config.cache_dir) / "tanglish_cache.json"
        self._ollama_reachable: Optional[bool] = None
        self.last_error: Optional[str] = None
        self._load_disk_cache()

    def _load_disk_cache(self) -> None:
        try:
            if self._cache_file.exists():
                raw = json.loads(self._cache_file.read_text(encoding="utf-8"))
                for k, v in raw.items():
                    self._cache[k] = ToolkitResult(
                        source_text=v["source_text"],
                        tamil_text=v["tamil_text"],
                        backend_used=v["backend_used"],
                        latency_sec=0.0,
                    )
        except Exception:
            pass

    def _save_disk_cache(self) -> None:
        try:
            self._cache_file.parent.mkdir(parents=True, exist_ok=True)
            serializable = {
                k: {
                    "source_text": v.source_text,
                    "tamil_text": v.tamil_text,
                    "backend_used": v.backend_used,
                }
                for k, v in self._cache.items()
            }
            self._cache_file.write_text(
                json.dumps(serializable, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def is_ollama_available(self, force_check: bool = False) -> bool:
        """Check quickly if an Ollama server is running at the configured URL."""
        if not self.config.load_heavy_models and self.config.tanglish_backend == "auto":
            return False
        if self._ollama_reachable is not None and not force_check:
            return self._ollama_reachable

        base_url = re.sub(r"/api/generate/?$", "", self.config.ollama_api_url.strip())
        tags_url = f"{base_url}/api/tags"
        try:
            req = urllib.request.Request(tags_url, method="GET")
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                self._ollama_reachable = resp.status == 200
        except Exception:
            self._ollama_reachable = False
        return self._ollama_reachable

    def _run_ollama(self, text: str, backend: str) -> Optional[str]:
        """Run OllamaTransliterator or SarvamTransliterator (from toolkit package or built-in)."""
        model = (
            self.config.sarvam_model
            if backend == "sarvam"
            else self.config.ollama_model
        )

        # Prefer installed tamil_edu_transliterate package if present
        try:
            if backend == "sarvam":
                from tamil_edu_transliterate.sarvam import SarvamTransliterator
                impl = SarvamTransliterator(
                    model=model,
                    url=self.config.ollama_api_url,
                    timeout=self.config.ollama_timeout_sec,
                )
            else:
                from tamil_edu_transliterate.ollama import OllamaTransliterator

                class _EngineeringOllamaTransliterator(OllamaTransliterator):
                    def _prompt(self, item: str) -> str:
                        return f"{_OLLAMA_INSTRUCTION}\n\n{_OLLAMA_FEWSHOT}Tanglish: {item}\nTamil:"

                impl = _EngineeringOllamaTransliterator(
                    model=model,
                    url=self.config.ollama_api_url,
                    timeout=self.config.ollama_timeout_sec,
                )
            out = impl.transliterate(text)
            if out and out.strip():
                return out.strip()
        except ImportError:
            pass
        except Exception as exc:
            self.last_error = f"tamil_edu_transliterate ({backend}): {exc}"
            logger.warning(self.last_error)
            return None

        # Built-in compatible HTTP client matching CaSc-6385/tamil-tanglish-toolkit
        if backend == "sarvam":
            prompt = (
                "Translate this Tanglish (Tamil written in English letters) into Tamil "
                "script. Keep real English words and punctuation as they are. "
                "Output only the Tamil line, nothing else:\n"
                f"{text}"
            )
        else:
            prompt = f"{_OLLAMA_INSTRUCTION}\n\n{_OLLAMA_FEWSHOT}Tanglish: {text}\nTamil:"

        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.0,
                "num_predict": 256,
                "stop": ["\nTanglish:", "\nTamil:", "\n\n"],
            },
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.config.ollama_api_url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.ollama_timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            cleaned = _clean_ollama_response(str(data.get("response", "")))
            return cleaned or None
        except Exception as exc:
            self.last_error = f"Ollama ({model}) failed: {exc}"
            logger.warning(self.last_error)
            return None

    def _run_aksharamukha(self, text: str) -> Optional[str]:
        """Run Aksharamukha rule-based Tanglish -> Tamil fallback."""
        try:
            from tamil_edu_transliterate.aksharamukha import AksharamukhaTransliterator
            impl = AksharamukhaTransliterator()
            out = impl.transliterate(text)
            return out.strip() if out else None
        except ImportError:
            pass
        except Exception as exc:
            self.last_error = f"tamil_edu_transliterate (aksharamukha): {exc}"
            logger.warning(self.last_error)

        try:
            from aksharamukha import transliterate as ak_transliterate
            grantha_marks = str.maketrans("", "", "¹²³⁴⁵⁶⁷⁸⁹⁰")
            tokens = re.findall(r"\s+|[^\w\s]|[\w]+", text, flags=re.UNICODE)
            out_parts = []
            for tok in tokens:
                if tok.isalpha() and not (len(tok) >= 2 and tok.isupper()):
                    converted = ak_transliterate.process("IAST", "Tamil", tok)
                    out_parts.append(converted.translate(grantha_marks))
                else:
                    out_parts.append(tok)
            return "".join(out_parts).strip()
        except Exception as exc:
            self.last_error = f"aksharamukha fallback failed: {exc}"
            return None

    def translate(self, text: str) -> Optional[ToolkitResult]:
        """Translate Tanglish text to Tamil script using the configured toolkit backend."""
        key = (text or "").strip()
        if not key:
            return None

        cache_key = f"{self.config.tanglish_backend}:{self.config.ollama_model}:{key}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        pref = (self.config.tanglish_backend or "auto").lower()
        if pref == "lexicon":
            return None

        start = time.perf_counter()
        result_text: Optional[str] = None
        used_backend = ""

        if pref in ("ollama", "sarvam"):
            if self.is_ollama_available(force_check=True):
                result_text = self._run_ollama(key, pref)
                if result_text:
                    model_tag = self.config.sarvam_model if pref == "sarvam" else self.config.ollama_model
                    used_backend = f"tamil-tanglish-toolkit ({pref}:{model_tag})"
        elif pref == "aksharamukha":
            result_text = self._run_aksharamukha(key)
            if result_text:
                used_backend = "tamil-tanglish-toolkit (aksharamukha)"
        else:
            # auto: try Ollama (gemma2) if server is running, then aksharamukha if installed
            if self.is_ollama_available():
                result_text = self._run_ollama(key, "ollama")
                if result_text:
                    used_backend = f"tamil-tanglish-toolkit (ollama:{self.config.ollama_model})"
            if not result_text:
                result_text = self._run_aksharamukha(key)
                if result_text:
                    used_backend = "tamil-tanglish-toolkit (aksharamukha)"

        if not result_text:
            return None

        res = ToolkitResult(
            source_text=key,
            tamil_text=result_text,
            backend_used=used_backend,
            latency_sec=round(time.perf_counter() - start, 4),
        )
        self._cache[cache_key] = res
        self._save_disk_cache()
        return res
