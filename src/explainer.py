"""ERRANT edit alignment and bilingual (English + Tamil) error explanation generator."""

from dataclasses import dataclass, field
import difflib
import json
from pathlib import Path
from typing import Dict, List, Optional

from src.config import PipelineConfig


@dataclass
class ErrorItem:
    """Single detected grammatical/spelling edit and its bilingual explanation."""

    original_span: str
    corrected_span: str
    errant_type: str
    category_label: str
    explanation_en: str
    explanation_ta: str


@dataclass
class ErrorReport:
    """Complete error report for one sentence pair (s_1 vs s_2)."""

    total_errors: int
    items: List[ErrorItem] = field(default_factory=list)
    backend_used: str = "errant"


class ErrorExplainer:
    """Aligns original and corrected sentences and explains each edit in EN & TA."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.templates = self._load_templates(config.error_templates_path)
        self._annotator = None
        self._errant_checked = False

    @staticmethod
    def _load_templates(path: Path) -> Dict[str, Dict[str, str]]:
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _get_errant_annotator(self):
        if self._errant_checked:
            return self._annotator
        self._errant_checked = True
        try:
            import errant
            self._annotator = errant.load("en")
        except Exception:
            self._annotator = None
        return self._annotator

    def _lookup_template(self, errant_type: str) -> Dict[str, str]:
        # Strip operation prefix (R:, M:, U:) to match template keys like VERB:SVA, DET, PREP
        core = errant_type.split(":", 1)[1] if ":" in errant_type else errant_type
        if core in self.templates:
            return self.templates[core]
        base = core.split(":")[0]
        if base in self.templates:
            return self.templates[base]
        return self.templates.get(
            "OTHER",
            {
                "label": "Grammar / Phrasing",
                "en": "Updated wording for grammatical correctness.",
                "ta": "இலக்கணத் திருத்தத்திற்காகச் சொல் மாற்றப்பட்டுள்ளது.",
            },
        )

    @staticmethod
    def _heuristic_edit_type(orig: str, corr: str) -> str:
        """Infer an ERRANT-style tag when full ERRANT/spaCy is not installed."""
        o_low, c_low = orig.lower().strip(), corr.lower().strip()
        determiners = {"a", "an", "the"}
        prepositions = {"in", "on", "at", "for", "with", "to", "of", "about", "into", "from"}

        if o_low in determiners or c_low in determiners:
            return "R:DET" if (orig and corr) else ("M:DET" if not orig else "U:DET")
        if o_low in prepositions or c_low in prepositions:
            return "R:PREP" if (orig and corr) else ("M:PREP" if not orig else "U:PREP")
        if o_low == c_low and orig != corr:
            return "R:ORTH"
        if orig.rstrip(".,!?") == corr.rstrip(".,!?"):
            return "R:PUNCT"
        if o_low.rstrip("s") == c_low.rstrip("s") and o_low != c_low:
            return "R:VERB:SVA"
        if difflib.SequenceMatcher(None, o_low, c_low).ratio() >= 0.75:
            return "R:SPELL"
        return "R:OTHER"

    def explain(self, original: str, corrected: str) -> ErrorReport:
        """Compare original vs corrected sentence and generate bilingual error report."""
        if original.strip() == corrected.strip():
            return ErrorReport(total_errors=0, items=[], backend_used="none")

        annotator = self._get_errant_annotator()
        items: List[ErrorItem] = []

        if annotator is not None:
            orig_parsed = annotator.parse(original)
            corr_parsed = annotator.parse(corrected)
            edits = annotator.annotate(orig_parsed, corr_parsed)
            for edit in edits:
                if edit.type == "noop":
                    continue
                tmpl = self._lookup_template(edit.type)
                items.append(
                    ErrorItem(
                        original_span=edit.o_str or "<missing>",
                        corrected_span=edit.c_str or "<removed>",
                        errant_type=edit.type,
                        category_label=tmpl["label"],
                        explanation_en=tmpl["en"],
                        explanation_ta=tmpl["ta"],
                    )
                )
            return ErrorReport(total_errors=len(items), items=items, backend_used="errant")

        # Token-level difflib alignment fallback (splitting punctuation separately)
        import re
        orig_tokens = re.findall(r"\w+(?:'\w+)?|[^\w\s]", original)
        corr_tokens = re.findall(r"\w+(?:'\w+)?|[^\w\s]", corrected)
        matcher = difflib.SequenceMatcher(None, orig_tokens, corr_tokens)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                continue
            o_span = " ".join(orig_tokens[i1:i2])
            c_span = " ".join(corr_tokens[j1:j2])
            etype = self._heuristic_edit_type(o_span, c_span)
            tmpl = self._lookup_template(etype)
            items.append(
                ErrorItem(
                    original_span=o_span or "<missing>",
                    corrected_span=c_span or "<removed>",
                    errant_type=etype,
                    category_label=tmpl["label"],
                    explanation_en=tmpl["en"],
                    explanation_ta=tmpl["ta"],
                )
            )

        return ErrorReport(total_errors=len(items), items=items, backend_used="difflib-fallback")
