"""Gradio Web Application for AI-Powered Multilingual Translation & Grammar Correction."""

import argparse
import difflib
import html
import inspect
import re
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr

from src.config import PipelineConfig
from src.pipeline import MultilingualNLPPipeline, PipelineResponse

CUSTOM_CSS = """
.app-hero {
    background: linear-gradient(135deg, #1e1b4b 0%, #312e81 52%, #0f766e 100%);
    color: #ffffff !important;
    border-radius: 16px;
    padding: 22px 26px;
    margin-bottom: 14px;
    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.14);
}
.app-hero h1 {
    margin: 0 0 8px 0 !important;
    font-size: 1.55rem !important;
    font-weight: 700 !important;
    color: #ffffff !important;
}
.app-hero p {
    margin: 0 0 12px 0 !important;
    color: #e2e8f0 !important;
    font-size: 0.95rem !important;
    line-height: 1.45 !important;
}
.hero-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}
.hero-pill {
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.24);
    color: #f8fafc;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
}
.status-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    padding: 10px 14px;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    margin-bottom: 10px;
}
.badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
}
.badge-lang { background: #e0e7ff; color: #3730a3; }
.badge-err { background: #fef3c7; color: #92400e; }
.badge-ok { background: #d1fae5; color: #065f46; }
.badge-term { background: #ccfbf1; color: #115e59; }
.badge-time { background: #f1f5f9; color: #334155; }
.compare-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 12px;
    margin-bottom: 10px;
}
.compare-card {
    border-radius: 14px;
    padding: 14px 16px;
    border: 1px solid #e2e8f0;
    background: #ffffff;
}
.compare-baseline {
    border-top: 4px solid #94a3b8;
    background: #f8fafc;
}
.compare-ours {
    border-top: 4px solid #0d9488;
    background: #f0fdfa;
}
.compare-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 8px;
}
.compare-title {
    font-weight: 700;
    font-size: 0.92rem;
    color: #0f172a;
}
.compare-tag {
    font-size: 0.72rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
    background: #e2e8f0;
    color: #334155;
}
.compare-ours .compare-tag {
    background: #ccfbf1;
    color: #115e59;
}
.compare-body {
    font-size: 0.98rem;
    line-height: 1.5;
    color: #0f172a;
    word-break: break-word;
}
.compare-note {
    margin-top: 8px;
    font-size: 0.78rem;
    color: #475569;
}
.diff-box {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 12px 14px;
    font-size: 0.95rem;
    line-height: 1.6;
    color: #0f172a;
}
.diff-del {
    background: #fee2e2;
    color: #991b1b;
    text-decoration: line-through;
    padding: 1px 4px;
    border-radius: 4px;
}
.diff-add {
    background: #dcfce7;
    color: #166534;
    font-weight: 600;
    padding: 1px 4px;
    border-radius: 4px;
}
.highlights-box {
    background: #eef2ff;
    border: 1px solid #c7d2fe;
    border-radius: 12px;
    padding: 12px 16px;
    margin-top: 8px;
    color: #1e1b4b;
}
.highlights-box ul {
    margin: 6px 0 0 18px;
    padding: 0;
}
.highlights-box li {
    margin-bottom: 4px;
    font-size: 0.88rem;
}
.err-card {
    border: 1px solid #e2e8f0;
    border-left: 4px solid #4f46e5;
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 8px;
    background: #ffffff;
}
.err-header {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    margin-bottom: 6px;
}
.err-type {
    background: #eef2ff;
    color: #3730a3;
    font-size: 0.75rem;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
}
.term-chip {
    display: inline-block;
    margin: 3px 6px 3px 0;
    padding: 4px 10px;
    border-radius: 8px;
    background: #f0fdfa;
    border: 1px solid #99f6e4;
    color: #134e4a;
    font-size: 0.82rem;
}
"""

SAMPLE_EXAMPLES = [
    ["Data structures is used for store datas efficiently.", None, "auto", "Tamil", True, True, False],
    ["CPU execute the instruction which is stored in RAM.", None, "auto", "Tamil", True, True, False],
    ["Algorithm are step by step procedure for solve $O(n log n)$ problem.", None, "auto", "Tamil", True, True, False],
    ["Deadlock enna? Simple aa explain pannunga.", None, "tanglish", "English", True, True, False],
    ["Compiler epdi work aagum? Konjam sollunga.", None, "tanglish", "Tamil", True, True, False],
    ["கணிப்பொறி நிரல்மொழிமாற்றி எவ்வாறு செயல்படுகிறது?", None, "ta", "English", True, True, False],
]

READY_STRIP = (
    "<div class='status-strip'><span class='badge badge-lang'>Ready</span>"
    "<span>Choose Type or Voice, give your input, then press the button.</span></div>"
)
TOKENS_PLACEHOLDER = "<em>Run a sentence to inspect protected terms and Tanglish mappings.</em>"
ERROR_PLACEHOLDER = "<p>Submit text or speech to see bilingual grammatical explanations.</p>"


def _esc(text: Optional[str]) -> str:
    return html.escape(text or "")


def render_inline_diff_html(original: str, corrected: str) -> str:
    """Render an inline token-level diff showing GEC fixes cleanly."""
    if not corrected:
        return "<div class='diff-box'><em>Grammar correction skipped for Tamil/Tanglish target output.</em></div>"
    if original.strip() == corrected.strip():
        return (
            "<div class='diff-box'>"
            f"<span class='badge badge-ok'>No Grammar Changes Needed</span> {_esc(corrected)}"
            "</div>"
        )

    orig_tokens = re.findall(r"\w+(?:'\w+)?|[^\w\s]", original)
    corr_tokens = re.findall(r"\w+(?:'\w+)?|[^\w\s]", corrected)
    matcher = difflib.SequenceMatcher(None, orig_tokens, corr_tokens)
    parts: List[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            parts.append(_esc(" ".join(corr_tokens[j1:j2])))
        elif tag == "replace":
            parts.append(f"<span class='diff-del'>{_esc(' '.join(orig_tokens[i1:i2]))}</span>")
            parts.append(f"<span class='diff-add'>{_esc(' '.join(corr_tokens[j1:j2]))}</span>")
        elif tag == "delete":
            parts.append(f"<span class='diff-del'>{_esc(' '.join(orig_tokens[i1:i2]))}</span>")
        elif tag == "insert":
            parts.append(f"<span class='diff-add'>{_esc(' '.join(corr_tokens[j1:j2]))}</span>")

    joined = " ".join(parts)
    joined = re.sub(r"\s+([,.!?;:])", r"\1", joined)
    return f"<div class='diff-box'>{joined}</div>"


def render_llm_meaning_html(english: str) -> str:
    """Shown instead of a diff when the Groq LLM understood the Tanglish/Tamil input."""
    return (
        "<div class='diff-box'>"
        "<span class='badge badge-ok'>Understood by Groq LLM</span> "
        f"English meaning: {_esc(english)}"
        "</div>"
    )


def render_status_strip(res: PipelineResponse) -> str:
    lang_map = {"en": "English (EN)", "ta": "Tamil (TA)", "tanglish": "Tanglish (Code-Mixed)"}
    tgt_map = {"en": "English", "ta": "Tamil"}
    lang_label = lang_map.get(res.detected_language, res.detected_language.upper())
    tgt_label = tgt_map.get(res.target_language, res.target_language.upper())

    err_count = res.error_report.total_errors
    err_badge = (
        f"<span class='badge badge-err'>{err_count} Grammar Fix(es)</span>"
        if err_count > 0
        else "<span class='badge badge-ok'>0 Grammar Errors</span>"
    )
    term_count = len(res.protected_terms)
    total_ms = round(res.latencies.get("total", 0.0) * 1000)

    return (
        "<div class='status-strip'>"
        f"<span class='badge badge-lang'>{_esc(lang_label)} -> {_esc(tgt_label)}</span>"
        f"{err_badge}"
        f"<span class='badge badge-term'>{term_count} Protected Term(s)</span>"
        f"<span class='badge badge-time'>Latency: {total_ms} ms</span>"
        "</div>"
    )


def render_comparison_html(res: PipelineResponse, show_comparison: bool) -> str:
    """Render side-by-side comparison between Normal Translation and Our Project."""
    ours_backend = res.backends.get("mt") or res.backends.get("gec") or "pipeline"
    ours_card = (
        "<div class='compare-card compare-ours'>"
        "<div class='compare-head'>"
        "<span class='compare-title'>Our Project (GEC + Glossary + Tanglish AI)</span>"
        f"<span class='compare-tag'>{_esc(ours_backend)}</span>"
        "</div>"
        f"<div class='compare-body'>{_esc(res.translated_output)}</div>"
        "<div class='compare-note'>Includes pre-translation grammar correction, Tanglish normalization, and engineering glossary protection.</div>"
        "</div>"
    )

    if show_comparison:
        base_text = res.baseline_translation or res.raw_input
        base_tag = res.baseline_backend or "normal-mt"
        baseline_card = (
            "<div class='compare-card compare-baseline'>"
            "<div class='compare-head'>"
            "<span class='compare-title'>Normal Translation (Baseline MT)</span>"
            f"<span class='compare-tag'>{_esc(base_tag)}</span>"
            "</div>"
            f"<div class='compare-body'>{_esc(base_text)}</div>"
            "<div class='compare-note'>Translates raw text directly without fixing grammar, normalizing Tanglish, or protecting technical terms.</div>"
            "</div>"
        )
        grid = f"<div class='compare-grid'>{baseline_card}{ours_card}</div>"
    else:
        grid = f"<div class='compare-grid'>{ours_card}</div>"

    highlights = "".join(f"<li>{_esc(item)}</li>" for item in res.comparison_highlights)
    highlights_block = (
        "<div class='highlights-box'>"
        "<strong>Why Our Project Improves on Normal Translation:</strong>"
        f"<ul>{highlights}</ul>"
        "</div>"
        if highlights
        else ""
    )
    return grid + highlights_block


def render_tokens_and_tanglish_html(res: PipelineResponse) -> str:
    sections: List[str] = []
    if res.tanglish_conversions:
        chips = "".join(
            f"<span class='term-chip'><b>{_esc(c['tanglish'])}</b> -> {_esc(c['tamil'])}</span>"
            for c in res.tanglish_conversions
        )
        sections.append(f"<div><strong>Tanglish Normalized:</strong><br/>{chips}</div>")

    if res.protected_terms:
        chips = "".join(
            f"<span class='term-chip'>[{_esc(t['kind'])}] <b>{_esc(t['original'])}</b> -> {_esc(t['tamil'])}</span>"
            for t in res.protected_terms
        )
        sections.append(f"<div style='margin-top:8px;'><strong>Protected Engineering Terms & Tokens:</strong><br/>{chips}</div>")

    if not sections:
        return "<em>No Tanglish tokens or protected technical terms detected in this input.</em>"
    return "".join(sections)


def format_error_report(error_report) -> str:
    """Format ERRANT edits into rich bilingual cards."""
    if error_report.total_errors == 0:
        return (
            "<div class='diff-box'>"
            "<span class='badge badge-ok'>Clean</span> No grammatical or spelling errors detected."
            "</div>"
        )

    cards: List[str] = [
        f"<p><strong>Total Errors Detected:</strong> {error_report.total_errors} "
        f"<em>(Alignment backend: {_esc(error_report.backend_used)})</em></p>"
    ]
    for idx, item in enumerate(error_report.items, start=1):
        cards.append(
            "<div class='err-card'>"
            "<div class='err-header'>"
            f"<strong>#{idx}</strong>"
            f"<span class='diff-del'>{_esc(item.original_span)}</span> -> "
            f"<span class='diff-add'>{_esc(item.corrected_span)}</span>"
            f"<span class='err-type'>{_esc(item.errant_type)} — {_esc(item.category_label)}</span>"
            "</div>"
            f"<div><strong>EN:</strong> {_esc(item.explanation_en)}</div>"
            f"<div style='margin-top:4px;'><strong>TA:</strong> {_esc(item.explanation_ta)}</div>"
            "</div>"
        )
    return "".join(cards)


def _glossary_rows(pipeline: MultilingualNLPPipeline, query: str = "") -> List[List[str]]:
    q = query.strip().lower()
    rows: List[List[str]] = []
    for eng, meta in sorted(pipeline.preprocessor.glossary.items()):
        ta = meta.get("tamil", "")
        cat = meta.get("category", "")
        if not q or q in eng.lower() or q in ta.lower() or q in cat.lower():
            rows.append([eng, ta, cat])
    return rows


def _tanglish_rows(pipeline: MultilingualNLPPipeline, query: str = "") -> List[List[str]]:
    q = query.strip().lower()
    rows: List[List[str]] = []
    for k, v in sorted(pipeline.preprocessor.tanglish_lexicon.items()):
        display_v = v if v else "(colloquial particle dropped)"
        if not q or q in k.lower() or q in display_v.lower():
            rows.append([k, display_v])
    return rows


def _llm_status_text(pipeline: MultilingualNLPPipeline) -> str:
    parts: List[str] = []
    if pipeline.tanglish_toolkit.is_ollama_available():
        parts.append(
            f"tamil-tanglish-toolkit (Ollama `{pipeline.config.ollama_model}`) is ON for Tanglish -> Tamil."
        )
    else:
        parts.append(
            "tamil-tanglish-toolkit is in Aksharamukha/lexicon fallback mode (start Ollama for gemma2 Tanglish translation)."
        )
    if pipeline.llm.available:
        parts.append(f"Groq LLM is ON ({pipeline.config.groq_llm_model}).")
    return " ".join(parts)


def build_interface(pipeline: MultilingualNLPPipeline) -> gr.Blocks:
    """Construct the modern Gradio Blocks UI."""
    theme = gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="teal",
        neutral_hue="slate",
    )

    blocks_kwargs: Dict[str, Any] = {"title": "AI Multilingual Translation & Grammar Assistant"}
    blocks_sig = inspect.signature(gr.Blocks.__init__)
    if "theme" in blocks_sig.parameters:
        blocks_kwargs["theme"] = theme
    if "css" in blocks_sig.parameters:
        blocks_kwargs["css"] = CUSTOM_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(
            """
            <div class="app-hero">
                <h1>AI Multilingual Translation &amp; Grammar Assistant</h1>
                <p>Built for Tamil-medium engineering students — compares <strong>Normal Translation</strong> against
                our <strong>Tanglish-aware, Grammar-Corrected &amp; Glossary-Protected</strong> NLP pipeline.</p>
                <div class="hero-pills">
                    <span class="hero-pill">Whisper ASR</span>
                    <span class="hero-pill">Tanglish -&gt; Tamil</span>
                    <span class="hero-pill">T5 / mT5 Grammar Fix</span>
                    <span class="hero-pill">Bilingual ERRANT (EN + TA)</span>
                    <span class="hero-pill">IndicTrans2 / NLLB + Glossary</span>
                    <span class="hero-pill">Neural TTS</span>
                </div>
            </div>
            """
        )

        history_state = gr.State([])

        with gr.Tabs():
            with gr.Tab("Translate & Correct"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        input_mode = gr.Radio(
                            choices=["Type", "Voice"],
                            value="Type",
                            label="Input Mode (only the selected mode is processed)",
                        )
                        text_in = gr.Textbox(
                            label="Typed Input (English / Tamil / Tanglish)",
                            placeholder="e.g., Data structures is used for store datas efficiently.",
                            lines=4,
                            visible=True,
                        )
                        audio_in = gr.Audio(
                            sources=["microphone", "upload"],
                            type="filepath",
                            label="Record / Upload Speech (16 kHz Whisper ASR)",
                            visible=False,
                        )
                        transcript_box = gr.Textbox(
                            label="Transcript (filled after speaking; edit it if a word is wrong, then press the button again)",
                            lines=3,
                            interactive=True,
                            visible=False,
                        )
                        with gr.Row():
                            src_lang = gr.Dropdown(
                                choices=["auto", "en", "ta", "tanglish"],
                                value="auto",
                                label="Input Language (use 'tanglish' for Tamil-English mix)",
                            )
                            tgt_lang = gr.Dropdown(
                                choices=["Tamil", "English"],
                                value="Tamil",
                                label="Target Language",
                            )
                        with gr.Row():
                            show_brackets = gr.Checkbox(
                                value=True,
                                label="Show English terms in brackets",
                            )
                            compare_baseline = gr.Checkbox(
                                value=True,
                                label="Compare with Normal Translation",
                            )
                        with gr.Row():
                            enable_tts = gr.Checkbox(
                                value=True,
                                label="Generate Voice Output (TTS)",
                            )
                            save_history = gr.Checkbox(
                                value=False,
                                label="Save to session history (opt-in)",
                            )
                        with gr.Row():
                            run_btn = gr.Button("Analyze, Correct & Translate", variant="primary", scale=3)
                            clear_btn = gr.Button("Clear", variant="secondary", scale=1)

                        gr.Markdown(f"*{_llm_status_text(pipeline)}*")
                        gr.Markdown(
                            "*Privacy notice: Uploaded or recorded audio is deleted immediately after transcription; "
                            "history is kept in memory only when opted in. Tamil/Tanglish text and audio are sent to "
                            "Groq's API for processing.*"
                        )

                    with gr.Column(scale=7):
                        status_html = gr.HTML(READY_STRIP)
                        comparison_html = gr.HTML("")
                        with gr.Row():
                            corrected_box = gr.Textbox(
                                label="Corrected English (s2)",
                                interactive=False,
                                lines=2,
                            )
                            translated_box = gr.Textbox(
                                label="Our Project Final Output (t)",
                                interactive=False,
                                lines=2,
                            )
                        diff_html = gr.HTML(label="Grammar Diff")
                        audio_out = gr.Audio(
                            label="Voice Playback (TTS)",
                            type="filepath",
                            interactive=False,
                        )

                with gr.Accordion("Preprocessing, Tanglish Normalization & Protected Glossary Terms", open=True):
                    detected_box = gr.Textbox(
                        label="Detected Language & Preprocessed Text (s1)",
                        interactive=False,
                    )
                    tokens_html = gr.HTML(TOKENS_PLACEHOLDER)

                with gr.Accordion("Bilingual Grammar Error Report (English & Tamil)", open=True):
                    error_html = gr.HTML(ERROR_PLACEHOLDER)

                gr.Examples(
                    examples=SAMPLE_EXAMPLES,
                    inputs=[text_in, audio_in, src_lang, tgt_lang, show_brackets, compare_baseline, enable_tts],
                    label="Sample Engineering Student Inputs",
                )

            with gr.Tab("Engineering Glossary & Tanglish Lexicon"):
                glossary_search = gr.Textbox(
                    label="Filter Terms",
                    placeholder="Search English term, Tamil word, or category (e.g., CPU, Operating Systems, enna)...",
                )
                with gr.Row():
                    glossary_df = gr.Dataframe(
                        headers=["English Term", "Tamil Equivalent", "Category"],
                        value=_glossary_rows(pipeline),
                        interactive=False,
                        label="Engineering Glossary",
                    )
                    tanglish_df = gr.Dataframe(
                        headers=["Tanglish Word", "Tamil Script"],
                        value=_tanglish_rows(pipeline),
                        interactive=False,
                        label="Tanglish Lexicon",
                    )

            with gr.Tab("Diagnostics, Latencies & History"):
                with gr.Row():
                    latency_json = gr.JSON(label="Per-Stage Latencies (seconds)")
                    backends_json = gr.JSON(label="Active Model Backends & Status")
                history_table = gr.Dataframe(
                    headers=[
                        "Input",
                        "Detected",
                        "Corrected English",
                        "Normal Translation",
                        "Our Project Output",
                    ],
                    interactive=False,
                    label="Opt-in Session History",
                )
                clear_hist_btn = gr.Button("Delete History")

        def on_mode_change(mode: str):
            is_voice = mode == "Voice"
            return (
                gr.update(visible=not is_voice),
                gr.update(visible=is_voice),
                gr.update(visible=is_voice),
            )

        def _diagnostics(extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
            info: Dict[str, Any] = {
                "device": pipeline.config.device,
                "llm": _llm_status_text(pipeline),
                "asr_last_error": pipeline.asr.last_error,
                "toolkit_last_error": pipeline.tanglish_toolkit.last_error,
                "llm_last_error": pipeline.llm.last_error,
                "gec_last_error": pipeline.gec.last_error,
                "mt_last_error": pipeline.translator.last_error,
                "tts_last_error": pipeline.tts.last_error,
            }
            if extra:
                info.update(extra)
            return info

        def on_submit(
            txt: str,
            aud: Optional[str],
            transcript: str,
            mode: str,
            src: str,
            tgt: str,
            brackets: bool,
            compare_flag: bool,
            tts_flag: bool,
            save_flag: bool,
            history: List[List[str]],
        ):
            voice_mode = mode == "Voice"
            text_for_run = ""
            audio_for_run: Optional[str] = None

            # Only the selected mode is processed.
            if voice_mode:
                if aud:
                    audio_for_run = aud
                elif (transcript or "").strip():
                    text_for_run = transcript.strip()  # re-run on an edited transcript
            else:
                text_for_run = (txt or "").strip()

            if not text_for_run and not audio_for_run:
                gr.Warning(
                    "Please record or upload speech first." if voice_mode else "Please type a sentence first."
                )
                return (
                    txt,
                    aud,
                    transcript,
                    "<div class='status-strip'><span class='badge badge-err'>Input Needed</span>"
                    "<span>Type a sentence, or switch to Voice and record/upload speech.</span></div>",
                    "",
                    "",
                    "",
                    "",
                    None,
                    "",
                    "<em>No input submitted yet.</em>",
                    ERROR_PLACEHOLDER,
                    {},
                    _diagnostics({"mode": mode}),
                    history or [],
                    history or [],
                )

            tgt_code = "ta" if tgt == "Tamil" else "en"
            try:
                res = pipeline.run(
                    text_input=text_for_run or None,
                    audio_path=audio_for_run,
                    source_language_hint=src,
                    target_language=tgt_code,
                    enable_tts=tts_flag,
                    show_english_terms_in_brackets=brackets,
                    discard_audio_after_asr=True,
                    compare_with_baseline=compare_flag,
                )
            except Exception as exc:
                gr.Warning(str(exc))
                return (
                    txt,
                    None if audio_for_run else aud,
                    transcript,
                    f"<div class='status-strip'><span class='badge badge-err'>Pipeline Error</span>"
                    f"<span>{_esc(str(exc))}</span></div>",
                    "",
                    "",
                    "",
                    "",
                    None,
                    "",
                    "<em>Processing could not complete.</em>",
                    f"<p>{_esc(str(exc))}</p>",
                    {},
                    _diagnostics({"error": str(exc), "mode": mode}),
                    history or [],
                    history or [],
                )

            if tts_flag and not res.audio_output_path:
                tts_msg = pipeline.tts.last_error or "TTS backend unavailable."
                gr.Info(f"Voice playback unavailable: {tts_msg}")

            pre_display = f"[{res.detected_language.upper()}] {res.preprocessed_text}"
            status_markup = render_status_strip(res)
            comp_markup = render_comparison_html(res, compare_flag)
            if res.backends.get("mt", "").startswith("groq-llm"):
                diff_markup = render_llm_meaning_html(res.corrected_english)
            else:
                diff_markup = render_inline_diff_html(res.preprocessed_text, res.corrected_english)
            tokens_markup = render_tokens_and_tanglish_html(res)
            report_markup = format_error_report(res.error_report)

            backends_info = _diagnostics(
                {
                    **res.backends,
                    "baseline": res.baseline_backend or "disabled",
                    "mode": mode,
                }
            )

            updated_history = list(history or [])
            if save_flag:
                updated_history.insert(
                    0,
                    [
                        res.raw_input,
                        res.detected_language,
                        res.corrected_english or "-",
                        res.baseline_translation or "-",
                        res.translated_output,
                    ],
                )
                updated_history = updated_history[: pipeline.config.max_history_items]

            # The recorded file is deleted after transcription, so clear the audio widget and
            # keep the transcript editable for a second run.
            next_audio = None if audio_for_run else aud
            next_transcript = res.raw_input if voice_mode else transcript

            return (
                txt,
                next_audio,
                next_transcript,
                status_markup,
                comp_markup,
                res.corrected_english,
                res.translated_output,
                diff_markup,
                res.audio_output_path,
                pre_display,
                tokens_markup,
                report_markup,
                res.latencies,
                backends_info,
                updated_history,
                updated_history,
            )

        def on_clear():
            return (
                "",
                None,
                "",
                READY_STRIP,
                "",
                "",
                "",
                "",
                None,
                "",
                TOKENS_PLACEHOLDER,
                ERROR_PLACEHOLDER,
            )

        outputs_list = [
            text_in,
            audio_in,
            transcript_box,
            status_html,
            comparison_html,
            corrected_box,
            translated_box,
            diff_html,
            audio_out,
            detected_box,
            tokens_html,
            error_html,
            latency_json,
            backends_json,
            history_state,
            history_table,
        ]

        input_mode.change(
            fn=on_mode_change,
            inputs=[input_mode],
            outputs=[text_in, audio_in, transcript_box],
        )

        run_btn.click(
            fn=on_submit,
            inputs=[
                text_in,
                audio_in,
                transcript_box,
                input_mode,
                src_lang,
                tgt_lang,
                show_brackets,
                compare_baseline,
                enable_tts,
                save_history,
                history_state,
            ],
            outputs=outputs_list,
        )

        clear_btn.click(
            fn=on_clear,
            inputs=[],
            outputs=[
                text_in,
                audio_in,
                transcript_box,
                status_html,
                comparison_html,
                corrected_box,
                translated_box,
                diff_html,
                audio_out,
                detected_box,
                tokens_html,
                error_html,
            ],
        )

        glossary_search.change(
            fn=lambda q: (_glossary_rows(pipeline, q), _tanglish_rows(pipeline, q)),
            inputs=[glossary_search],
            outputs=[glossary_df, tanglish_df],
        )

        clear_hist_btn.click(
            fn=lambda: ([], []),
            inputs=[],
            outputs=[history_state, history_table],
        )

    demo._custom_theme = theme
    demo._custom_css = CUSTOM_CSS
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Gradio Web UI")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio link (for Colab/Kaggle)")
    parser.add_argument("--dry-run", action="store_true", help="Run without loading heavy GPU models")
    parser.add_argument("--preload", action="store_true", help="Preload all models once at startup for fast requests")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    cfg = PipelineConfig(
        load_heavy_models=not args.dry_run,
        preload_on_startup=args.preload,
    )
    pipeline = MultilingualNLPPipeline(cfg)
    demo = build_interface(pipeline)

    launch_kwargs: Dict[str, Any] = {
        "server_name": "0.0.0.0",
        "server_port": args.port,
        "share": args.share,
    }
    launch_sig = inspect.signature(demo.launch)
    blocks_sig = inspect.signature(gr.Blocks.__init__)
    if "theme" not in blocks_sig.parameters and "theme" in launch_sig.parameters:
        launch_kwargs["theme"] = getattr(demo, "_custom_theme", None)
    if "css" not in blocks_sig.parameters and "css" in launch_sig.parameters:
        launch_kwargs["css"] = getattr(demo, "_custom_css", None)

    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
