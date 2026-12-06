# AI-Powered Multilingual Translation and Grammar Correction Using NLP

An integrated, speech-enabled NLP learning assistant for **Tamil-medium engineering students**, combining:
1. **Speech Recognition ($f_{\text{asr}}$):** OpenAI Whisper (16 kHz mono, multilingual EN/TA/auto, plus optional ultra-fast Groq Whisper API for low-end/CPU setups).
2. **Language ID & Tanglish Preprocessing ($f_{\text{pre}}$):** Token-level script detection (English, Tamil, Romanized Tamil / Tanglish), Tanglish-to-Tamil transliteration (`IndicXlit` + lexicon fallback), and **protected token shielding** for formulas, code identifiers, acronyms, and engineering terms.
3. **Grammar Correction ($f_{\text{gec}}$) & Bilingual Explanation:** Fine-tuned `mT5` (with LoRA/PEFT support) + `ERRANT` edit classification mapped to **English and Tamil** rule templates.
4. **Terminology-Aware Translation ($f_{\text{mt}}$):** `IndicTrans2` (English $\leftrightarrow$ Tamil) with placeholder masking and engineering glossary restoration.
5. **Text-to-Speech ($f_{\text{tts}}$):** Neural Tamil/English voice output via `edge-tts` (zero GPU required).
6. **Evaluation Protocol:** Quantitative benchmarking for **WER**, **ERRANT $F_{0.5}$**, **BLEU**, **chrF**, **Term Accuracy**, **Latency**, and **Correction Gain ($G$)**.

---

## Project Structure

```text
├── app.py                       # Gradio Web UI (works on Colab, HF Spaces, and local)
├── requirements.txt             # Python dependencies
├── data/
│   ├── glossary.json            # Bilingual EN-TA engineering term glossary
│   ├── error_templates.json     # Bilingual EN-TA explanations per ERRANT edit type
│   ├── tanglish_lexicon.json    # Common Tanglish -> Tamil script mapping
│   └── student_gec_sample.jsonl # Sample student technical GEC & translation benchmark pairs
├── notebooks/
│   └── Cloud_GPU_Runner.ipynb   # Ready-to-run Colab / Kaggle notebook
├── src/
│   ├── config.py                # Model IDs, defaults, and runtime configuration
│   ├── asr.py                   # Whisper ASR (local + Groq API mode)
│   ├── preprocess.py            # Language ID, Tanglish transliteration, token masking
│   ├── gec.py                   # mT5 grammar & spelling correction (LoRA supported)
│   ├── explainer.py             # ERRANT alignment & bilingual error explanation
│   ├── translator.py            # IndicTrans2 EN<->TA translation + glossary restoration
│   ├── tts.py                   # Edge-TTS / gTTS voice synthesis
│   ├── pipeline.py              # End-to-end orchestrator & routing logic
│   ├── train_gec.py             # Free T4 GPU LoRA fine-tuning script for mT5
│   └── evaluate.py              # WER, F0.5, BLEU, chrF, Term Accuracy, Correction Gain G
└── tests/
    └── test_pipeline.py         # Unit tests for preprocessing, routing, explainer & metrics
```

---

## Quick Start (Free Cloud GPU — Recommended for Low-End Laptops)

1. Push this folder to a **GitHub** repository.
2. Open [Google Colab](https://colab.research.google.com/) or [Kaggle Notebooks](https://www.kaggle.com/code).
3. Select **GPU T4** (Colab) or **GPU T4 x2 / P100** (Kaggle).
4. Open `notebooks/Cloud_GPU_Runner.ipynb`, clone your repo, run `pip install -r requirements.txt`, and launch `python app.py --share` to get a live public web link!

## Local Testing (CPU-Only / No GPU Needed for Core Logic)

You can run the unit tests and lightweight demo mode locally on any laptop:

```bash
python -m unittest discover -s tests -v
```
