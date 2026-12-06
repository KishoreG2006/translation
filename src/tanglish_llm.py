"""LLM-assisted understanding of Tanglish / Tamil text (Groq chat completions).

Tanglish (Tamil written in English letters, mixed with English words) is hard for a lexicon
plus a generic MT model. A large language model understands the intent far better, so this
module asks one for a clean English and a clean Tamil rendering in a single JSON reply.
The pipeline falls back to the original lexicon + IndicTrans2 path if this module fails.
"""

from dataclasses import dataclass
import json
import logging
import re
import time
from typing import Dict, List, Optional

from src.config import PipelineConfig

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are an expert Tamil linguist and engineering teacher. The input comes from a "
    "Tamil-medium engineering student and may be typed or produced by speech recognition. "
    "It is one of: (a) Tanglish: Tamil written in English letters, usually mixed with English "
    "technical words; (b) Tamil script, possibly with English words; (c) English.\n"
    "Understand the real meaning and reply with ONE JSON object with exactly these keys:\n"
    '  "detected": "tanglish" or "tamil" or "english"\n'
    '  "english": fluent, grammatically correct English with the same meaning\n'
    '  "tamil": natural, grammatically correct Tamil in Tamil script\n'
    "Rules:\n"
    "- Translate only. Never answer a question and never add information.\n"
    "- Keep numbers, formulas, code, function names and acronyms exactly as written.\n"
    "- Keep the engineering terms listed below in English script in BOTH outputs.\n"
    "- If the text looks like speech-recognition output, silently fix likely recognition "
    "mistakes using the engineering context.\n"
    "- Output the JSON object only, with no extra text."
)

# (input, JSON reply) examples that teach the format and the style.
FEW_SHOT: List[tuple] = [
    (
        "Deadlock enna? Simple aa explain pannunga.",
        {
            "detected": "tanglish",
            "english": "What is deadlock? Please explain it simply.",
            "tamil": "Deadlock என்றால் என்ன? எளிமையாக விளக்குங்கள்.",
        },
    ),
    (
        "Indha circuit la voltage romba kammiya irukku.",
        {
            "detected": "tanglish",
            "english": "The voltage in this circuit is very low.",
            "tamil": "இந்த circuit-இல் voltage மிகவும் குறைவாக உள்ளது.",
        },
    ),
    (
        "naan indha program ah run panna mudiyala",
        {
            "detected": "tanglish",
            "english": "I am not able to run this program.",
            "tamil": "என்னால் இந்த program-ஐ run செய்ய முடியவில்லை.",
        },
    ),
    (
        "கணிப்பொறி நிரல்மொழிமாற்றி எவ்வாறு செயல்படுகிறது?",
        {
            "detected": "tamil",
            "english": "How does a compiler work?",
            "tamil": "கணிப்பொறி நிரல்மொழிமாற்றி எவ்வாறு செயல்படுகிறது?",
        },
    ),
]


@dataclass
class LLMResult:
    """Output of the LLM understanding stage."""

    english: str
    tamil: str
    detected: str  # 'tanglish' | 'tamil' | 'english'
    latency_sec: float
    model: str


class TanglishLLM:
    """Understands Tanglish / Tamil input with a Groq-hosted LLM."""

    def __init__(self, config: PipelineConfig, glossary_terms: Optional[List[str]] = None):
        self.config = config
        self.glossary_terms = sorted({t for t in (glossary_terms or []) if t})[:250]
        self._client = None
        self._cache: Dict[str, LLMResult] = {}
        self.last_error: Optional[str] = None

    @property
    def available(self) -> bool:
        return bool(self.config.use_llm_for_indic and self.config.groq_api_key)

    def _get_client(self):
        if self._client is None:
            from groq import Groq

            self._client = Groq(api_key=self.config.groq_api_key, timeout=30.0)
        return self._client

    def _build_messages(self, text: str) -> List[Dict[str, str]]:
        system = SYSTEM_PROMPT
        if self.glossary_terms:
            system += "\nEngineering terms: " + ", ".join(self.glossary_terms)
        messages: List[Dict[str, str]] = [{"role": "system", "content": system}]
        for example_in, example_out in FEW_SHOT:
            messages.append({"role": "user", "content": f"Input: {example_in}"})
            messages.append({"role": "assistant", "content": json.dumps(example_out, ensure_ascii=False)})
        messages.append({"role": "user", "content": f"Input: {text}"})
        return messages

    @staticmethod
    def _parse(content: str) -> dict:
        content = (content or "").strip()
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content).strip()
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", content, re.DOTALL)
            if not match:
                raise
            return json.loads(match.group(0))

    def understand(self, text: str) -> Optional[LLMResult]:
        """Return English + Tamil renderings of the text, or None if the LLM is unavailable or fails."""
        key = (text or "").strip()
        if not key or not self.available:
            return None
        if key in self._cache:
            return self._cache[key]

        start = time.perf_counter()
        try:
            client = self._get_client()
            messages = self._build_messages(key)
            try:
                resp = client.chat.completions.create(
                    model=self.config.groq_llm_model,
                    messages=messages,
                    temperature=0.0,
                    max_tokens=600,
                    response_format={"type": "json_object"},
                )
            except Exception as json_mode_exc:
                logger.warning("Groq JSON mode failed (%s); retrying without it.", json_mode_exc)
                resp = client.chat.completions.create(
                    model=self.config.groq_llm_model,
                    messages=messages,
                    temperature=0.0,
                    max_tokens=600,
                )
            data = self._parse(resp.choices[0].message.content or "")
        except Exception as exc:
            self.last_error = str(exc)
            logger.warning("Groq LLM understanding failed: %s", exc)
            return None

        detected = str(data.get("detected", "tanglish")).strip().lower()
        if detected not in ("tanglish", "tamil", "english"):
            detected = "tanglish"
        english = str(data.get("english", "")).strip()
        tamil = str(data.get("tamil", "")).strip()
        if not english and not tamil:
            self.last_error = "LLM returned an empty result."
            return None

        self.last_error = None
        result = LLMResult(
            english=english,
            tamil=tamil,
            detected=detected,
            latency_sec=round(time.perf_counter() - start, 4),
            model=self.config.groq_llm_model,
        )
        self._cache[key] = result
        return result
