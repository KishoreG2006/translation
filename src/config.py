"""Central configuration for models, devices, and data paths."""

from dataclasses import dataclass, field
from pathlib import Path
import os

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"


def detect_device() -> str:
    """Return 'cuda' if a CUDA GPU is available, otherwise 'cpu'."""
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


@dataclass
class PipelineConfig:
    """Configuration for the multilingual NLP pipeline."""

    # Paths
    glossary_path: Path = DATA_DIR / "glossary.json"
    error_templates_path: Path = DATA_DIR / "error_templates.json"
    tanglish_lexicon_path: Path = DATA_DIR / "tanglish_lexicon.json"

    # Model identifiers (cloud-friendly defaults)
    whisper_model_size: str = os.getenv("WHISPER_MODEL_SIZE", "small")
    whisper_backend: str = os.getenv("WHISPER_BACKEND", "auto")  # auto | groq | faster-whisper | openai-whisper | transformers
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")

    # Groq LLM used to understand Tanglish / Tamil and produce English + Tamil.
    # Check console.groq.com/docs/models if this model is ever retired.
    groq_llm_model: str = os.getenv("GROQ_LLM_MODEL", "llama-3.3-70b-versatile")
    use_llm_for_indic: bool = os.getenv("USE_LLM_FOR_INDIC", "1") != "0"

    # CaSc-6385/tamil-tanglish-toolkit settings (free, local Tanglish -> Tamil)
    tanglish_backend: str = os.getenv("TRANSLITERATE_BACKEND", "auto")  # auto | ollama | sarvam | aksharamukha | lexicon
    ollama_model: str = os.getenv("OLLAMA_MODEL", "gemma2:2b")
    sarvam_model: str = os.getenv("SARVAM_MODEL", "hf.co/mradermacher/sarvam-translate-i1-GGUF:Q4_K_M")
    ollama_api_url: str = os.getenv("OLLAMA_API_URL", "http://127.0.0.1:11434/api/generate")
    ollama_timeout_sec: int = int(os.getenv("OLLAMA_TIMEOUT_S", "120"))

    gec_model_name: str = os.getenv("GEC_MODEL_NAME", "grammarly/coedit-large")
    gec_lora_path: str = os.getenv("GEC_LORA_PATH", "")  # Optional fine-tuned LoRA adapter path or HF repo

    # IndicTrans2 defaults: use distilled 200M for low-VRAM (free T4) or 1B for full quality
    mt_en_ta_model: str = os.getenv("MT_EN_TA_MODEL", "ai4bharat/indictrans2-en-indic-dist-200M")
    mt_ta_en_model: str = os.getenv("MT_TA_EN_MODEL", "ai4bharat/indictrans2-indic-en-dist-200M")
    mt_fallback_model: str = os.getenv("MT_FALLBACK_MODEL", "facebook/nllb-200-distilled-600M")

    # TTS voices (edge-tts)
    tts_ta_voice: str = "ta-IN-PallaviNeural"
    tts_en_voice: str = "en-IN-NeerjaNeural"

    # Execution mode
    device: str = field(default_factory=detect_device)
    show_english_terms_in_brackets: bool = True
    load_heavy_models: bool = True  # Set False for fast unit tests / dry-run mode
    preload_on_startup: bool = False
    cache_dir: Path = Path(os.getenv("TRANSLATION_CACHE_DIR", str(ROOT_DIR / ".cache")))
    max_history_items: int = 20
