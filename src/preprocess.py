"""Language identification, Tanglish preprocessing, and technical token protection."""

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import time
from typing import Dict, List, Optional, Tuple

from src.config import PipelineConfig

TAMIL_UNICODE_RE = re.compile(r"[\u0B80-\u0BFF]+")
FORMULA_RE = re.compile(r"(\$[^$]+\$|\b[A-Za-z]\s*=\s*[A-Za-z0-9_+\-*/^()\s]+\b|\bO\([^)]+\))")
CODE_IDENT_RE = re.compile(r"\b(?:[a-z]+_[a-z0-9_]+|[a-z]+[A-Z][A-Za-z0-9]*|[A-Za-z_][A-Za-z0-9_]*\(\))\b")
ACRONYM_RE = re.compile(r"\b[A-Z]{2,6}\b")


@dataclass
class ProtectedToken:
    """Represents a masked formula, code identifier, acronym, or glossary term."""

    placeholder: str
    original: str
    kind: str  # 'glossary' | 'formula' | 'code' | 'acronym'
    tamil_equivalent: Optional[str] = None


@dataclass
class PreprocessResult:
    """Output returned by f_pre(s_0)."""

    original_text: str
    normalized_text: str          # s_1 (with Tanglish transliterated if applicable)
    masked_text: str              # Text with protected tokens replaced by placeholders
    detected_language: str        # 'en' | 'ta' | 'tanglish'
    token_labels: List[Tuple[str, str]] = field(default_factory=list)
    protected_tokens: Dict[str, ProtectedToken] = field(default_factory=dict)
    transliteration_applied: bool = False
    latency_sec: float = 0.0


class TextPreprocessor:
    """Implements f_pre: language ID, normalization, Tanglish handling, and token shielding."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.glossary = self._load_json(config.glossary_path)
        self.tanglish_lexicon = self._load_json(config.tanglish_lexicon_path)
        self._xlit_engine = None
        self._xlit_checked = False

        # Sort glossary keys longest-first so multi-word terms (e.g., "binary tree") match first
        self._sorted_terms = sorted(self.glossary.keys(), key=len, reverse=True)

    @staticmethod
    def _load_json(path: Path) -> Dict:
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _get_xlit_engine(self):
        if self._xlit_checked:
            return self._xlit_engine
        self._xlit_checked = True
        if not self.config.load_heavy_models:
            return None
        try:
            from ai4bharat.transliteration import XlitEngine
            self._xlit_engine = XlitEngine("ta", beam_width=4, rescore=True)
        except Exception:
            self._xlit_engine = None
        return self._xlit_engine

    @staticmethod
    def normalize_whitespace_and_punct(text: str) -> str:
        text = re.sub(r"\s+", " ", text.strip())
        text = re.sub(r"\s+([,.!?;:])", r"\1", text)
        return text

    def classify_token(self, token: str) -> str:
        """Label a single token as 'ta', 'tanglish', or 'en'."""
        if TAMIL_UNICODE_RE.search(token):
            return "ta"
        clean = re.sub(r"^[^\w]+|[^\w]+$", "", token).lower()
        if not clean:
            return "en"
        if clean in self.tanglish_lexicon and self.tanglish_lexicon[clean] != clean:
            return "tanglish"
        # Detect common Romanized Tamil verb/question suffixes for customized Tanglish inputs
        if re.search(r"(?:unga|ngal|aagudhu|varudhu|pogudhu|pannu|sollu|iruku|irukku|theriy|puriy)$", clean):
            return "tanglish"
        return "en"

    def detect_language(self, text: str, language_hint: Optional[str] = None) -> Tuple[str, List[Tuple[str, str]]]:
        """Classify text as 'en', 'ta', or 'tanglish' and return token labels."""
        tokens = text.split()
        labels = [(tok, self.classify_token(tok)) for tok in tokens]

        if language_hint and language_hint.lower() in ("en", "english", "ta", "tamil", "tanglish"):
            hint_map = {"english": "en", "en": "en", "tamil": "ta", "ta": "ta", "tanglish": "tanglish"}
            return hint_map[language_hint.lower()], labels

        counts = {"en": 0, "ta": 0, "tanglish": 0}
        for _, lbl in labels:
            counts[lbl] += 1

        if counts["tanglish"] > 0:
            return "tanglish", labels
        if counts["ta"] > 0 and counts["en"] > 0:
            return "tanglish" if counts["en"] >= counts["ta"] else "ta", labels
        if counts["ta"] > 0:
            return "ta", labels
        return "en", labels

    def transliterate_tanglish(self, text: str, token_labels: List[Tuple[str, str]]) -> Tuple[str, bool]:
        """Transliterate Romanized Tamil spans to Tamil script while preserving English terms."""
        xlit = self._get_xlit_engine()
        converted_tokens: List[str] = []
        changed = False

        for token, label in token_labels:
            match = re.match(r"^([^\w]*)(.*?)([^\w]*)$", token)
            prefix, core, suffix = match.groups() if match else ("", token, "")
            lower_core = core.lower()

            if label == "tanglish":
                if lower_core in self.tanglish_lexicon:
                    ta_word = self.tanglish_lexicon[lower_core]
                    if ta_word == "":
                        changed = True
                        continue
                    if ta_word != lower_core:
                        converted_tokens.append(f"{prefix}{ta_word}{suffix}")
                        changed = True
                        continue
                if xlit is not None and core.isalpha():
                    try:
                        preds = xlit.translit_word(lower_core, topk=1)
                        if preds and preds.get("ta"):
                            converted_tokens.append(f"{prefix}{preds['ta'][0]}{suffix}")
                            changed = True
                            continue
                    except Exception:
                        pass
            converted_tokens.append(token)

        return " ".join(converted_tokens), changed

    def shield_code_and_formulas(self, text: str) -> Tuple[str, Dict[str, ProtectedToken]]:
        """Shield only math formulas and code identifiers (keeps natural nouns visible for GEC)."""
        protected: Dict[str, ProtectedToken] = {}
        working = text
        idx = 0

        def _register(original: str, kind: str) -> str:
            nonlocal idx
            placeholder = f"XTERM{idx}X"
            idx += 1
            protected[placeholder] = ProtectedToken(
                placeholder=placeholder,
                original=original,
                kind=kind,
                tamil_equivalent=None,
            )
            return placeholder

        working = FORMULA_RE.sub(lambda m: _register(m.group(0), "formula"), working)
        working = CODE_IDENT_RE.sub(lambda m: _register(m.group(0), "code"), working)
        return working, protected

    def shield_protected_tokens(self, text: str) -> Tuple[str, Dict[str, ProtectedToken]]:
        """Replace glossary terms, formulas, code identifiers, and acronyms with placeholders."""
        protected: Dict[str, ProtectedToken] = {}
        working = text
        idx = 0

        def _register(original: str, kind: str, ta_eq: Optional[str] = None) -> str:
            nonlocal idx
            placeholder = f"XTERM{idx}X"
            idx += 1
            protected[placeholder] = ProtectedToken(
                placeholder=placeholder,
                original=original,
                kind=kind,
                tamil_equivalent=ta_eq,
            )
            return placeholder

        # 1. Formulas and Big-O expressions
        def _sub_formula(m: re.Match) -> str:
            return _register(m.group(0), "formula")

        working = FORMULA_RE.sub(_sub_formula, working)

        # 2. Code identifiers (snake_case, camelCase, function calls)
        def _sub_code(m: re.Match) -> str:
            return _register(m.group(0), "code")

        working = CODE_IDENT_RE.sub(_sub_code, working)

        # 3. Engineering glossary terms (case-insensitive whole word/phrase match)
        for term in self._sorted_terms:
            pattern = re.compile(rf"(?<!XTERM)\b{re.escape(term)}\b", re.IGNORECASE)
            if pattern.search(working):
                ta_eq = self.glossary[term].get("tamil")
                working = pattern.sub(lambda m: _register(m.group(0), "glossary", ta_eq), working)

        # 4. Remaining uppercase acronyms (e.g., HTTP, API, ALU)
        def _sub_acronym(m: re.Match) -> str:
            tok = m.group(0)
            if tok.startswith("XTERM"):
                return tok
            return _register(tok, "acronym")

        working = ACRONYM_RE.sub(_sub_acronym, working)
        return working, protected

    def restore_tokens(
        self,
        text: str,
        protected_tokens: Dict[str, ProtectedToken],
        target_language: str = "ta",
        show_english_in_brackets: bool = True,
    ) -> str:
        """Restore protected placeholders after translation or correction."""
        restored = text
        for placeholder, info in protected_tokens.items():
            if target_language == "ta" and info.tamil_equivalent:
                replacement = (
                    f"{info.tamil_equivalent} ({info.original})"
                    if show_english_in_brackets
                    else info.tamil_equivalent
                )
            else:
                replacement = info.original

            # Match exact or slightly spaced/lowercased placeholder produced by MT models
            num_match = re.search(r"\d+", placeholder)
            num_str = num_match.group(0) if num_match else ""
            fuzzy_pat = re.compile(
                rf"(?:X\s*TERM\s*{num_str}\s*X|__\s*TERM\s*_\s*{num_str}\s*__)",
                re.IGNORECASE,
            )
            if fuzzy_pat.search(restored):
                restored = fuzzy_pat.sub(lambda _: replacement, restored)
            elif placeholder in restored:
                restored = restored.replace(placeholder, replacement)
        return restored

    def process(self, text: str, language_hint: Optional[str] = None, mask_tokens: bool = True) -> PreprocessResult:
        """Run full f_pre pipeline on raw input string s_0."""
        start = time.perf_counter()
        cleaned = self.normalize_whitespace_and_punct(text)
        detected_lang, labels = self.detect_language(cleaned, language_hint=language_hint)

        normalized = cleaned
        translit_applied = False
        if detected_lang == "tanglish":
            normalized, translit_applied = self.transliterate_tanglish(cleaned, labels)

        if mask_tokens:
            masked, protected = self.shield_protected_tokens(normalized)
        else:
            masked, protected = normalized, {}

        latency = time.perf_counter() - start
        return PreprocessResult(
            original_text=text,
            normalized_text=normalized,
            masked_text=masked,
            detected_language=detected_lang,
            token_labels=labels,
            protected_tokens=protected,
            transliteration_applied=translit_applied,
            latency_sec=round(latency, 4),
        )
