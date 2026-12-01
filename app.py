"""Gradio Web Application for AI-Powered Multilingual Translation & Grammar Correction."""

import argparse
from typing import List, Tuple

import gradio as gr

from src.config import PipelineConfig
from src.pipeline import MultilingualNLPPipeline

SAMPLE_EXAMPLES = [
    ["Data structures is used for store datas efficiently.", None, "auto", "Tamil", True, False],
    ["CPU execute the instruction which is stored in RAM.", None, "auto", "Tamil", True, False],
    ["Deadlock enna? Simple aa explain pannunga.", None, "tanglish", "English", True, False],
    ["கணிப்பொறி நிரல்மொழிமாற்றி எவ்வாறு செயல்படுகிறது?", None, "ta", "English", True, False],
]


def format_error_report(error_report) -> str:
    """Format ERRANT edits into clean bilingual markdown."""
    if error_report.total_errors == 0:
        return "No grammatical or spelling errors detected."

    lines = [f"**Total Errors Detected:** {error_report.total_errors}\n"]
    for idx, item in enumerate(error_report.items, start=1):
        lines.append(
            f"{idx}. **`{item.original_span}` -> `{item.corrected_span}`** "
            f"(`{item.errant_type}` — *{item.category_label}*)\n"
            f"   - **EN:** {item.explanation_en}\n"
            f"   - **TA:** {item.explanation_ta}"
        )
    return "\n".join(lines)


def build_interface(pipeline: MultilingualNLPPipeline) -> gr.Blocks:
    """Construct the Gradio Blocks UI matching Section IV-F of the paper."""
    with gr.Blocks(title="AI Multilingual Translation & Grammar Assistant", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# AI-Powered Multilingual Translation & Grammar Correction\n"
            "Designed for Tamil-medium engineering students — supports **English, Tamil, and Tanglish** "
            "with **Whisper ASR**, **mT5 Grammar Correction**, **Bilingual ERRANT Explanations**, "
            "**IndicTrans2 + Engineering Glossary**, and **Neural TTS**.\n\n"
            "*Privacy notice: Uploaded/recorded audio is discarded after transcription by default; "
            "history is stored only when opted in below.*"
        )

        history_state = gr.State([])

        with gr.Row():
            with gr.Column(scale=1):
                text_in = gr.Textbox(
                    label="Typed Input (English / Tamil / Tanglish)",
                    placeholder="e.g., Data structures is used for store datas efficiently.",
                    lines=3,
                )
                audio_in = gr.Audio(
                    sources=["microphone", "upload"],
                    type="filepath",
                    label="Or Record / Upload Speech (16 kHz Whisper ASR)",
                )
                with gr.Row():
                    src_lang = gr.Dropdown(
                        choices=["auto", "en", "ta", "tanglish"],
                        value="auto",
                        label="Input Language",
                    )
                    tgt_lang = gr.Dropdown(
                        choices=["Tamil", "English"],
                        value="Tamil",
                        label="Target Language",
                    )
                with gr.Row():
                    show_brackets = gr.Checkbox(
                        value=True,
                        label="Show English technical terms in brackets",
                    )
                    enable_tts = gr.Checkbox(
                        value=True,
                        label="Generate Voice Output (TTS)",
                    )
                    save_history = gr.Checkbox(
                        value=False,
                        label="Save to session history (opt-in)",
                    )
                run_btn = gr.Button("Analyze, Correct & Translate", variant="primary")

            with gr.Column(scale=1):
                detected_box = gr.Textbox(label="Detected Language & Preprocessed Text (s1)", interactive=False)
                corrected_box = gr.Textbox(label="Corrected English (s2)", interactive=False, lines=2)
                translated_box = gr.Textbox(label="Translated Output (t)", interactive=False, lines=3)
                audio_out = gr.Audio(label="Voice Playback (TTS)", interactive=False)

        with gr.Accordion("Bilingual Error Report (English & Tamil)", open=True):
            error_md = gr.Markdown("Submit text or speech to see grammatical explanations.")

        with gr.Accordion("Latency Breakdown & Session History", open=False):
            latency_json = gr.JSON(label="Per-Stage Latencies (seconds)")
            history_table = gr.Dataframe(
                headers=["Input", "Detected", "Corrected English", "Translated Output"],
                interactive=False,
                label="Opt-in Session History",
            )
            clear_btn = gr.Button("Delete History")

        gr.Examples(
            examples=SAMPLE_EXAMPLES,
            inputs=[text_in, audio_in, src_lang, tgt_lang, show_brackets, enable_tts],
            label="Sample Engineering Student Inputs",
        )

        def on_submit(
            txt: str,
            aud: str,
            src: str,
            tgt: str,
            brackets: bool,
            tts_flag: bool,
            save_flag: bool,
            history: List[List[str]],
        ) -> Tuple[str, str, str, str, str, dict, List[List[str]], List[List[str]]]:
            tgt_code = "ta" if tgt == "Tamil" else "en"
            res = pipeline.run(
                text_input=txt,
                audio_path=aud,
                source_language_hint=src,
                target_language=tgt_code,
                enable_tts=tts_flag,
                show_english_terms_in_brackets=brackets,
                discard_audio_after_asr=True,
            )

            pre_display = f"[{res.detected_language.upper()}] {res.preprocessed_text}"
            report_md = format_error_report(res.error_report)

            updated_history = list(history or [])
            if save_flag:
                updated_history.insert(
                    0,
                    [res.raw_input, res.detected_language, res.corrected_english or "-", res.translated_output],
                )
                updated_history = updated_history[: pipeline.config.max_history_items]

            return (
                pre_display,
                res.corrected_english,
                res.translated_output,
                res.audio_output_path,
                report_md,
                res.latencies,
                updated_history,
                updated_history,
            )

        run_btn.click(
            fn=on_submit,
            inputs=[text_in, audio_in, src_lang, tgt_lang, show_brackets, enable_tts, save_history, history_state],
            outputs=[
                detected_box,
                corrected_box,
                translated_box,
                audio_out,
                error_md,
                latency_json,
                history_state,
                history_table,
            ],
        )

        clear_btn.click(
            fn=lambda: ([], []),
            inputs=[],
            outputs=[history_state, history_table],
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Gradio Web UI")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio link (for Colab/Kaggle)")
    parser.add_argument("--dry-run", action="store_true", help="Run without loading heavy GPU models")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    cfg = PipelineConfig(load_heavy_models=not args.dry_run)
    pipeline = MultilingualNLPPipeline(cfg)
    demo = build_interface(pipeline)
    demo.launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
