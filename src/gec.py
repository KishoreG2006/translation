"""Grammar and spelling correction module using fine-tuned mT5 (with LoRA support)."""

from dataclasses import dataclass
import json
from pathlib import Path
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
    """Corrects grammatical and spelling errors using fine-tuned T5/mT5 (or rule fallback)."""

    TASK_PREFIX = "grammar: "
    CORRUPT_SENTINEL_RE = re.compile(
        r"<(?:extra_id|exact_output|pad|unk)(?:_\d*)?>", re.IGNORECASE
    )

    def __init__(self, config: PipelineConfig):
        self.config = config
        self._tokenizer = None
        self._model = None
        self._mode: Optional[str] = None
        self._effective_model_name: str = config.gec_model_name
        self.last_error: Optional[str] = None

    def _resolve_model_and_lora(self) -> tuple[str, str]:
        """Resolve compatible base model + LoRA adapter without loading raw un-finetuned mT5."""
        model_name = self.config.gec_model_name
        lora_path = self.config.gec_lora_path

        # If a LoRA directory is given, inspect its adapter_config.json to match its base model
        if lora_path:
            adapter_cfg = Path(lora_path) / "adapter_config.json"
            if adapter_cfg.exists():
                try:
                    data = json.loads(adapter_cfg.read_text(encoding="utf-8"))
                    base_from_cfg = data.get("base_model_name_or_path")
                    if base_from_cfg:
                        model_name = base_from_cfg
                except Exception:
                    pass
        elif "mt5" in model_name.lower() and "gec" not in model_name.lower() and "grammar" not in model_name.lower():
            # Un-finetuned google/mt5-* emits <extra_id_0> sentinels on GEC prompts; switch to fine-tuned GEC
            model_name = "grammarly/coedit-large"

        return model_name, lora_path

    def _task_prefix(self) -> str:
        if "coedit" in self._effective_model_name.lower():
            return "Fix grammatical errors in this sentence: "
        return self.TASK_PREFIX

    @staticmethod
    def _post_gec_technical_cleanup(text: str) -> str:
        """Apply safe uncountable technical noun fixes after neural GEC."""
        for pat, repl in [
            (r"\bdatas\b", "data"),
            (r"\binformations\b", "information"),
            (r"\bsoftwares\b", "software"),
            (r"\bhardwares\b", "hardware"),
        ]:
            text = re.sub(pat, repl, text, flags=re.IGNORECASE)
        return text

    def _load_mt5(self) -> bool:
        if self._mode is not None:
            return self._mode == "mt5"

        if not self.config.load_heavy_models:
            self._mode = "fallback"
            return False

        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            model_name, lora_path = self._resolve_model_and_lora()
            self._effective_model_name = model_name

            self._tokenizer = AutoTokenizer.from_pretrained(model_name)
            base_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

            if lora_path:
                from peft import PeftModel
                base_model = PeftModel.from_pretrained(base_model, lora_path)

            self._model = base_model.to(self.config.device)
            self._model.eval()
            self._mode = "mt5"
            return True
        except Exception as exc:
            self.last_error = str(exc)
            self._mode = "fallback"
            return False

    @staticmethod
    def _lightweight_rule_fallback(text: str) -> str:
        """General + technical rule-based GEC fallback when heavy models are disabled or unavailable."""
        corrected = text.strip()
        if not corrected:
            return corrected

        # 1. Remove accidental duplicate consecutive words (e.g., "the the", "is is")
        corrected = re.sub(
            r"\b(the|a|an|is|are|was|were|in|on|at|to|for|of|and|or|that|this)\s+\1\b",
            r"\1",
            corrected,
            flags=re.IGNORECASE,
        )

        # 2. Common typos, uncountable technical nouns, and domain-specific phrasing
        replacements = [
            (r"\bteh\b", "the"),
            (r"\brecieve\b", "receive"),
            (r"\bseperate\b", "separate"),
            (r"\bdefinately\b", "definitely"),
            (r"\bexplaination\b", "explanation"),
            (r"\balgoritm\b", "algorithm"),
            (r"\bprograming\b", "programming"),
            (r"\bfuntion\b", "function"),
            (r"\blangauge\b", "language"),
            (r"\bdiference\b", "difference"),
            (r"\befficently\b", "efficiently"),
            (r"\bcomputor\b", "computer"),
            (r"\bbecuase\b", "because"),
            (r"\bstuding\b", "studying"),
            (r"\boccured\b", "occurred"),
            (r"\bdatas\b", "data"),
            (r"\binformations\b", "information"),
            (r"\bsoftwares\b", "software"),
            (r"\bhardwares\b", "hardware"),
            (r"\bequipments\b", "equipment"),
            (r"\bknowledges\b", "knowledge"),
            (r"\badvices\b", "advice"),
            (r"\bfeedbacks\b", "feedback"),
            (r"\bused for store\b", "used for storing"),
            (r"\bused for ([a-z]+)(?<![aeiou]e)e\b", r"used for \1ing"),
            (r"\bfor solve\b", "for solving"),
            (r"\bexplain about\b", "explain"),
            (r"\bstructures is\b", "structures are"),
            (r"\bwhat are the difference\b", "what is the difference"),
            (r"\bCPU execute\b", "The CPU executes"),
            (r"\bCompiler convert\b", "A compiler converts"),
            (r"\bDeadlock happen\b", "A deadlock happens"),
            (r"\bRecursion mean\b", "Recursion means"),
            (r"\bPolymorphism mean\b", "Polymorphism means"),
            (r"\bThe bus carry\b", "The bus carries"),
            (r"\bAlgorithm are\b", "An algorithm is"),
            (r"\bCache memory store\b", "Cache memory stores"),
            (r"\bDatabase help\b", "A database helps"),
            (r"\bPointer hold\b", "A pointer holds"),
            (r"\bInheritance allow\b", "Inheritance allows"),
            (r"\bLinked list consist\b", "A linked list consists"),
            (r"\bNeural network learn\b", "A neural network learns"),
            (r"\bEncryption protect\b", "Encryption protects"),
            (r"\bOperating system manage\b", "An operating system manages"),
            (r"\bThread is smallest\b", "A thread is the smallest"),
            (r"\bHash table provide\b", "A hash table provides"),
            (r"\bProtocol define\b", "A protocol defines"),
            (r"\bBandwidth determine\b", "Bandwidth determines"),
            (r"\bArray store\b", "An array stores"),
            (r"\btwo process\b", "two processes"),
            (r"\bhigh level language\b", "a high-level language"),
        ]
        for pattern, repl in replacements:
            corrected = re.sub(pattern, repl, corrected, flags=re.IGNORECASE)

        # 3. General pronoun/subject-verb agreement & modal verb form
        general_grammar = [
            (r"\bI\s+(?:is|are)\b", "I am"),
            (r"\b(he|she|it)\s+are\b", r"\1 is"),
            (r"\b(he|she|it)\s+were\b", r"\1 was"),
            (r"\b(he|she|it)\s+have\b", r"\1 has"),
            (r"\b(he|she|it)\s+don't\b", r"\1 doesn't"),
            (r"\b(he|she|it)\s+do not\b", r"\1 does not"),
            (r"\b(they|we|you)\s+is\b", r"\1 are"),
            (r"\b(they|we|you)\s+was\b", r"\1 were"),
            (r"\b(they|we|you)\s+has\b", r"\1 have"),
            (r"\b(they|we|you|I)\s+doesn't\b", r"\1 don't"),
            (r"\b(they|we|you|I)\s+does not\b", r"\1 do not"),
            (r"\b(can|could|will|would|should|must|may|might|does|doesn't|do|don't|did|didn't)\s+(works|runs|stores|means|takes|gives|helps|uses|creates|makes|needs|knows|has)\b",
             lambda m: f"{m.group(1)} {'have' if m.group(2).lower() == 'has' else m.group(2)[:-1]}"),
            (r"\bused for\s+(store|process|manage|sort|search|compute|analyze|create|build|run|save|send|read|write|learn|solve|hold|connect)\b",
             lambda m: f"used for {m.group(1)[:-1] if m.group(1).endswith('e') else m.group(1)}ing"),
            (r"\ba\s+([aeiou][a-z]+)\b",
             lambda m: f"a {m.group(1)}" if re.match(r"^(?:user|use|unit|uniform|universal|university|unique|one|once)", m.group(1), re.I) else f"an {m.group(1)}"),
            (r"\ban\s+([bcdfghjklmnpqrstvwxyz][a-z]+)\b",
             lambda m: f"an {m.group(1)}" if re.match(r"^(?:hour|honest|honor|heir)", m.group(1), re.I) else f"a {m.group(1)}"),
        ]
        for pattern, repl in general_grammar:
            corrected = re.sub(pattern, repl, corrected, flags=re.IGNORECASE)

        # Normalize whitespace and ensure proper sentence casing & punctuation
        corrected = re.sub(r"\s+", " ", corrected).strip()
        corrected = re.sub(r"\s+([,.!?;:])", r"\1", corrected)
        corrected = corrected[0].upper() + corrected[1:]
        if corrected[-1] not in ".!?":
            corrected += "."
        return corrected

    def _is_valid_correction(self, original: str, candidate: str) -> bool:
        """Reject empty, sentinel-corrupted, or severely truncated model outputs."""
        if not candidate or self.CORRUPT_SENTINEL_RE.search(candidate):
            return False
        orig_words = original.split()
        cand_words = candidate.split()
        if len(orig_words) >= 3 and len(cand_words) < max(1, len(orig_words) // 2):
            return False
        # Preserve any masked formula/code placeholders present in the input
        for tok in re.findall(r"XTERM\d+X|__TERM_\d+__", original):
            if tok not in candidate:
                return False
        return True

    def correct(self, text: str) -> GECResult:
        """Correct grammar and spelling in an English sentence."""
        start = time.perf_counter()
        if not text.strip():
            return GECResult(text, text, "noop", 0.0)

        if self._load_mt5():
            import torch

            prompt = f"{self._task_prefix()}{text}"
            inputs = self._tokenizer(
                prompt,
                return_tensors="pt",
                max_length=256,
                truncation=True,
            ).to(self.config.device)

            gen_kwargs = {
                "max_new_tokens": 256,
                "num_beams": 4,
                "early_stopping": True,
            }
            if getattr(self._tokenizer, "eos_token_id", None) is not None:
                gen_kwargs["eos_token_id"] = self._tokenizer.eos_token_id
            if getattr(self._tokenizer, "pad_token_id", None) is not None:
                gen_kwargs["pad_token_id"] = self._tokenizer.pad_token_id

            try:
                with torch.no_grad():
                    outputs = self._model.generate(**inputs, **gen_kwargs)
                corrected = self._tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
            except Exception as exc:
                self.last_error = str(exc)
                corrected = ""

            backend = (
                f"{self._effective_model_name}+lora"
                if self.config.gec_lora_path
                else self._effective_model_name
            )

            # Guard against un-finetuned mT5 sentinel tokens (<extra_id_0> / <exact_output_0>) or collapsed output
            if not self._is_valid_correction(text, corrected):
                corrected = self._lightweight_rule_fallback(text)
                backend = f"{backend}->rule-fallback(sentinel-guard)"
            else:
                corrected = self._post_gec_technical_cleanup(corrected)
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
