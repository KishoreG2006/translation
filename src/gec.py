"""Grammar and spelling correction module using fine-tuned mT5 (with LoRA support)."""

from dataclasses import dataclass
import re
import time
from typing import Optional

from src.config import PipelineConfig


@dataclass
class GECResult:
    """Output returned by f_gec(s_1)."""

    input_text: str
    corrected_text: str
    backend_used: str
    latency_sec: float


class GrammarCorrector:
    """Corrects grammatical and spelling errors using mT5 (or lightweight fallback)."""

    TASK_PREFIX = "grammar: "

    def __init__(self, config: PipelineConfig):
        self.config = config
        self._tokenizer = None
        self._model = None
        self._mode: Optional[str] = None

    def _load_mt5(self) -> bool:
        if self._mode is not None:
            return self._mode == "mt5"

        if not self.config.load_heavy_models:
            self._mode = "fallback"
            return False

        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.config.gec_model_name)
            base_model = AutoModelForSeq2SeqLM.from_pretrained(self.config.gec_model_name)

            if self.config.gec_lora_path:
                from peft import PeftModel
                base_model = PeftModel.from_pretrained(base_model, self.config.gec_lora_path)

            self._model = base_model.to(self.config.device)
            self._model.eval()
            self._mode = "mt5"
            return True
        except Exception:
            self._mode = "fallback"
            return False

    @staticmethod
    def _lightweight_rule_fallback(text: str) -> str:
        """Minimal rule-based GEC fallback when heavy models are disabled or unavailable."""
        corrected = text.strip()
        if not corrected:
            return corrected

        # Normalize common technical learner mistakes
        replacements = [
            (r"\bdatas\b", "data"),
            (r"\binformations\b", "information"),
            (r"\bused for store\b", "used for storing"),
            (r"\bexplain about\b", "explain"),
            (r"\bis used for ([a-z]+ing)\b", r"is used for \1"),
            (r"\bstructures is\b", "structures are"),
            (r"\bwhat are the difference\b", "what is the difference"),
            (r"\bCPU execute\b", "The CPU executes"),
            (r"\bCompiler convert\b", "A compiler converts"),
            (r"\bDeadlock happen\b", "A deadlock happens"),
            (r"\bRecursion mean\b", "Recursion means"),
            (r"\btwo process\b", "two processes"),
        ]
        for pattern, repl in replacements:
            corrected = re.sub(pattern, repl, corrected, flags=re.IGNORECASE)

        # Capitalize first character and ensure trailing punctuation
        corrected = corrected[0].upper() + corrected[1:]
        if corrected[-1] not in ".!?":
            corrected += "."
        return corrected

    def correct(self, text: str) -> GECResult:
        """Correct grammar and spelling in an English sentence."""
        start = time.perf_counter()
        if not text.strip():
            return GECResult(text, text, "noop", 0.0)

        if self._load_mt5():
            import torch

            prompt = f"{self.TASK_PREFIX}{text}"
            inputs = self._tokenizer(
                prompt,
                return_tensors="pt",
                max_length=256,
                truncation=True,
            ).to(self.config.device)

            with torch.no_grad():
                outputs = self._model.generate(
                    **inputs,
                    max_new_tokens=256,
                    num_beams=4,
                    early_stopping=True,
                )
            corrected = self._tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
            backend = "mt5-lora" if self.config.gec_lora_path else "mt5"
        else:
            corrected = self._lightweight_rule_fallback(text)
            backend = "rule-fallback"

        latency = time.perf_counter() - start
        return GECResult(
            input_text=text,
            corrected_text=corrected,
            backend_used=backend,
            latency_sec=round(latency, 4),
        )
