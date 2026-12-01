"""Unit tests for preprocessing, routing, error explanation, and evaluation metrics."""

import unittest

from src.config import PipelineConfig
from src.evaluate import compute_correction_gain, compute_f05, compute_term_accuracy, compute_wer
from src.pipeline import MultilingualNLPPipeline


class TestMultilingualPipeline(unittest.TestCase):
    def setUp(self):
        self.cfg = PipelineConfig(load_heavy_models=False)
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
        self.assertIn("__TERM_", pre.masked_text)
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

    def test_tanglish_to_english_routing(self):
        res_en = self.pipeline.run(
            text_input="Deadlock enna? explain pannunga",
            target_language="en",
            enable_tts=False,
        )
        self.assertEqual(res_en.detected_language, "tanglish")
        self.assertIn("என்ன", res_en.preprocessed_text)
        self.assertIn("Deadlock", res_en.translated_output)

        res_ta = self.pipeline.run(
            text_input="Deadlock enna? explain pannunga",
            target_language="ta",
            enable_tts=False,
        )
        self.assertIn("முட்டுக்கட்டை நிலை (Deadlock)", res_ta.translated_output)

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


if __name__ == "__main__":
    unittest.main()
