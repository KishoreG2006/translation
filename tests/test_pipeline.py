"""Unit tests for preprocessing, routing, sentinel guards, baseline comparison, and evaluation metrics."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.config import PipelineConfig
from src.evaluate import compute_correction_gain, compute_f05, compute_term_accuracy, compute_wer
from src.pipeline import MultilingualNLPPipeline
from src.preprocess import ProtectedToken
from src.tanglish_toolkit import _clean_ollama_response


class TestMultilingualPipeline(unittest.TestCase):
    def setUp(self):
        self.cfg = PipelineConfig(
            load_heavy_models=False,
            tanglish_backend="lexicon",
            gec_model_name="grammarly/coedit-large",
        )
        self.pipeline = MultilingualNLPPipeline(self.cfg)

    def test_language_detection_english_tamil_tanglish(self):
        en_res = self.pipeline.preprocessor.process("CPU executes instructions in RAM.")
        self.assertEqual(en_res.detected_language, "en")

        ta_res = self.pipeline.preprocessor.process("கணிப்பொறி எவ்வாறு செயல்படுகிறது?")
        self.assertEqual(ta_res.detected_language, "ta")

        tanglish_res = self.pipeline.preprocessor.process("Deadlock enna? Simple aa explain pannunga.")
        self.assertEqual(tanglish_res.detected_language, "tanglish")
        self.assertTrue(tanglish_res.transliteration_applied)
        self.assertIn("என்ன", tanglish_res.normalized_text)

    def test_token_shielding_and_restoration(self):
        text = "CPU uses cache and O(n log n) algorithm."
        pre = self.pipeline.preprocessor.process(text)
        self.assertIn("XTERM", pre.masked_text)
        self.assertNotIn("algorithm", pre.masked_text.lower())

        restored_ta = self.pipeline.preprocessor.restore_tokens(
            pre.masked_text,
            pre.protected_tokens,
            target_language="ta",
            show_english_in_brackets=True,
        )
        self.assertIn("மையச் செயலகம் (CPU)", restored_ta)
        self.assertIn("வழிமுறை (algorithm)", restored_ta)
        self.assertIn("O(n log n)", restored_ta)

    def test_restore_tokens_handles_legacy_placeholders_and_backslashes(self):
        tokens = {
            "__TERM_0__": ProtectedToken(
                placeholder="__TERM_0__",
                original=r"$\alpha + \beta$",
                kind="formula",
            )
        }
        restored = self.pipeline.preprocessor.restore_tokens(
            "Use __TERM_0__ here.", tokens, target_language="ta"
        )
        self.assertIn(r"$\alpha + \beta$", restored)

    def test_english_pipeline_correction_and_bilingual_explanation(self):
        res = self.pipeline.run(
            text_input="Data structures is used for store datas efficiently.",
            target_language="ta",
            enable_tts=False,
        )
        self.assertEqual(res.detected_language, "en")
        self.assertEqual(
            res.corrected_english,
            "Data structures are used for storing data efficiently.",
        )
        self.assertGreater(res.error_report.total_errors, 0)
        first_err = res.error_report.items[0]
        self.assertTrue(len(first_err.explanation_en) > 0)
        self.assertTrue(len(first_err.explanation_ta) > 0)

    def test_english_glossary_terms_still_corrected_before_translation(self):
        res = self.pipeline.run(
            text_input="CPU execute the instruction which is stored in RAM.",
            target_language="ta",
            enable_tts=False,
        )
        self.assertEqual(
            res.corrected_english,
            "The CPU executes the instruction which is stored in RAM.",
        )
        self.assertIn("மையச் செயலகம் (CPU)", res.translated_output)
        self.assertIn("தற்காலிக நினைவகம் (RAM)", res.translated_output)
        self.assertNotEqual(res.baseline_translation, res.translated_output)
        self.assertTrue(len(res.comparison_highlights) > 0)

    def test_tanglish_to_english_and_tamil_routing(self):
        res_en = self.pipeline.run(
            text_input="Deadlock enna? explain pannunga",
            target_language="en",
            enable_tts=False,
        )
        self.assertEqual(res_en.detected_language, "tanglish")
        self.assertIn("என்ன", res_en.preprocessed_text)
        self.assertIn("Deadlock", res_en.translated_output)
        self.assertTrue(len(res_en.tanglish_conversions) >= 2)

        res_ta = self.pipeline.run(
            text_input="Deadlock enna? explain pannunga",
            target_language="ta",
            enable_tts=False,
        )
        self.assertIn("முட்டுக்கட்டை நிலை (Deadlock)", res_ta.translated_output)
        self.assertNotEqual(res_ta.baseline_translation, res_ta.translated_output)

    def test_gec_sentinel_guard_and_unfinetuned_mt5_protection(self):
        gec = self.pipeline.gec
        self.assertFalse(gec._is_valid_correction("Data structures is used.", "<extra_id_0>"))
        self.assertFalse(gec._is_valid_correction("Data structures is used.", "<exact_output_0>"))
        self.assertFalse(gec._is_valid_correction("This sentence has five words.", "short"))
        self.assertTrue(
            gec._is_valid_correction("Data structures is used.", "Data structures are used.")
        )

        mt5_cfg = PipelineConfig(gec_model_name="google/mt5-small", gec_lora_path="", load_heavy_models=False)
        mt5_gec = MultilingualNLPPipeline(mt5_cfg).gec
        resolved_model, _ = mt5_gec._resolve_model_and_lora()
        self.assertEqual(resolved_model, "grammarly/coedit-large")
        self.assertEqual(self.pipeline.gec._task_prefix(), "Fix grammatical errors in this sentence: ")

    def test_empty_input_raises_value_error(self):
        with self.assertRaises(ValueError):
            self.pipeline.run(text_input="   ", audio_path=None)

    def test_customized_english_and_tanglish_inputs(self):
        res_en = self.pipeline.run(
            text_input="He don't knows teh algoritm for recieve datas",
            target_language="ta",
            enable_tts=False,
        )
        self.assertIn("doesn't know", res_en.corrected_english.lower())
        self.assertIn("the", res_en.corrected_english.lower())
        self.assertIn("receive", res_en.corrected_english.lower())
        self.assertIn("data", res_en.corrected_english.lower())
        self.assertIn("வழிமுறை (algorithm)", res_en.translated_output)

        res_ta = self.pipeline.run(
            text_input="vanakkam idhu epdi aagudhu",
            target_language="ta",
            enable_tts=False,
        )
        self.assertEqual(res_ta.detected_language, "tanglish")
        self.assertIn("வணக்கம்", res_ta.preprocessed_text)
        self.assertIn("ஆகிறது", res_ta.preprocessed_text)

    def test_asr_and_tts_graceful_handling(self):
        with self.assertRaises(FileNotFoundError):
            self.pipeline.asr.transcribe("nonexistent_audio_file.wav", language_hint="ta")

        cleaned = self.pipeline.tts._clean_for_speech("`CPU` -> **RAM**")
        self.assertEqual(cleaned, "CPU to RAM")
        tts_noop = self.pipeline.tts.synthesize("   ", language="ta")
        self.assertIsNone(tts_noop.audio_path)
        self.assertEqual(tts_noop.backend_used, "noop")

    def test_evaluation_metrics(self):
        self.assertEqual(compute_wer("the cpu executes fast", "the cpu executes fast"), 0.0)
        self.assertAlmostEqual(compute_wer("one two three four", "one two five four"), 0.25)
        self.assertAlmostEqual(compute_f05(0.8, 0.4), 0.6667, places=4)

        gain = compute_correction_gain(
            mt_uncorrected=["wrong text here"],
            mt_corrected=["right text matched"],
            references=["right text matched"],
        )
        self.assertGreaterEqual(gain["gain_bleu"], 0.0)

        acc = compute_term_accuracy(
            translations=["மையச் செயலகம் (CPU) வேலை செய்கிறது"],
            sources=["CPU works well"],
            glossary=self.pipeline.preprocessor.glossary,
        )
        self.assertEqual(acc, 1.0)

    def test_tanglish_toolkit_ollama_integration_and_caching(self):
        self.assertEqual(
            _clean_ollama_response('```tamil\nTamil: "நேற்று நான் நடந்தேன்."\n```'),
            "நேற்று நான் நடந்தேன்.",
        )

        cfg = PipelineConfig(load_heavy_models=False, tanglish_backend="ollama")
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg.cache_dir = Path(tmpdir)
            pipe = MultilingualNLPPipeline(cfg)

            class _FakeResp:
                def __init__(self, status: int, body: dict):
                    self.status = status
                    self._body = body

                def read(self):
                    return json.dumps(self._body).encode("utf-8")

                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc, tb):
                    return False

            calls = []

            def fake_urlopen(req, timeout=10):
                calls.append(req.full_url)
                if req.full_url.endswith("/api/tags"):
                    return _FakeResp(200, {"models": []})
                return _FakeResp(200, {"response": "Deadlock என்றால் என்ன? எளிமையாக விளக்குங்கள்."})

            with patch("urllib.request.urlopen", side_effect=fake_urlopen):
                res1 = pipe.run(
                    text_input="Deadlock enna? Simple aa explain pannunga.",
                    target_language="ta",
                    enable_tts=False,
                )
                self.assertEqual(res1.detected_language, "tanglish")
                self.assertEqual(res1.translated_output, "Deadlock என்றால் என்ன? எளிமையாக விளக்குங்கள்.")
                self.assertIn("tamil-tanglish-toolkit (ollama:", res1.backends["mt"])

                # New pipeline instance should hit disk cache without calling Ollama again
                call_count_after_first = len(calls)
                pipe2 = MultilingualNLPPipeline(cfg)
                res2 = pipe2.run(
                    text_input="Deadlock enna? Simple aa explain pannunga.",
                    target_language="ta",
                    enable_tts=False,
                )
                self.assertEqual(res2.translated_output, res1.translated_output)
                self.assertEqual(len(calls), call_count_after_first)

    def test_vendored_tamil_edu_transliterate_and_preload(self):
        import tamil_edu_transliterate

        tokens = tamil_edu_transliterate.tokenize("CPU ku speed venum")
        self.assertEqual(tokens[0].kind, tamil_edu_transliterate.TokenKind.ENGLISH)
        self.assertEqual(tokens[2].kind, tamil_edu_transliterate.TokenKind.TANGLISH)

        status1 = self.pipeline.preload_models()
        self.assertEqual(status1["status"], "dry_run_skipped")
        status2 = self.pipeline.preload_models()
        self.assertEqual(status2["status"], "already_loaded")


if __name__ == "__main__":
    unittest.main()
