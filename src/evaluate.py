"""Evaluation protocol metrics from Section V of the paper: WER, F0.5, BLEU, chrF, Term Accuracy, and Correction Gain G."""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from src.config import PipelineConfig
from src.pipeline import MultilingualNLPPipeline


def compute_wer(reference: str, hypothesis: str) -> float:
    """Word Error Rate: (S + D + I) / N using word-level Levenshtein distance."""
    ref_words = reference.strip().split()
    hyp_words = hypothesis.strip().split()
    n = len(ref_words)
    if n == 0:
        return 0.0 if len(hyp_words) == 0 else 1.0

    dp = [[0] * (len(hyp_words) + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(len(hyp_words) + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, len(hyp_words) + 1):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,       # deletion
                dp[i][j - 1] + 1,       # insertion
                dp[i - 1][j - 1] + cost # substitution
            )
    return round(dp[n][len(hyp_words)] / n, 4)


def compute_f05(precision: float, recall: float) -> float:
    """F0.5 score weighting precision above recall: (1 + 0.5^2)*P*R / (0.5^2*P + R)."""
    if precision == 0.0 and recall == 0.0:
        return 0.0
    beta_sq = 0.25
    return round(((1.0 + beta_sq) * precision * recall) / (beta_sq * precision + recall), 4)


def compute_corpus_bleu_chrf(hypotheses: Sequence[str], references: Sequence[str]) -> Tuple[float, float]:
    """Compute corpus BLEU and chrF using sacrebleu, with lightweight n-gram fallback."""
    try:
        import sacrebleu
        bleu = sacrebleu.corpus_bleu(list(hypotheses), [list(references)]).score
        chrf = sacrebleu.corpus_chrf(list(hypotheses), [list(references)]).score
        return round(bleu, 2), round(chrf, 2)
    except ImportError:
        # Simple unigram overlap fallback (scaled 0-100) for zero-dependency environments
        scores = []
        for hyp, ref in zip(hypotheses, references):
            h_set = set(hyp.split())
            r_set = set(ref.split())
            if not r_set:
                scores.append(100.0 if not h_set else 0.0)
            else:
                scores.append(100.0 * len(h_set & r_set) / max(len(h_set), 1))
        avg = round(sum(scores) / max(len(scores), 1), 2)
        return avg, avg


def compute_term_accuracy(
    translations: Sequence[str],
    sources: Sequence[str],
    glossary: Dict[str, Dict[str, str]],
) -> float:
    """Share of engineering glossary terms appearing in sources whose Tamil term is preserved."""
    total_terms = 0
    matched_terms = 0
    for src, hyp in zip(sources, translations):
        src_low = src.lower()
        for eng_term, entry in glossary.items():
            if eng_term in src_low:
                total_terms += 1
                ta_term = entry.get("tamil", "")
                if ta_term and ta_term in hyp:
                    matched_terms += 1
    if total_terms == 0:
        return 1.0
    return round(matched_terms / total_terms, 4)


def compute_correction_gain(
    mt_uncorrected: Sequence[str],
    mt_corrected: Sequence[str],
    references: Sequence[str],
) -> Dict[str, float]:
    """Eq. (8): G = Q(f_mt(s_2), r) - Q(f_mt(s_1), r) for BLEU and chrF."""
    bleu_raw, chrf_raw = compute_corpus_bleu_chrf(mt_uncorrected, references)
    bleu_corr, chrf_corr = compute_corpus_bleu_chrf(mt_corrected, references)
    return {
        "bleu_uncorrected": bleu_raw,
        "bleu_corrected": bleu_corr,
        "gain_bleu": round(bleu_corr - bleu_raw, 2),
        "chrf_uncorrected": chrf_raw,
        "chrf_corrected": chrf_corr,
        "gain_chrf": round(chrf_corr - chrf_raw, 2),
    }


def evaluate_dataset(
    dataset_path: Path,
    load_heavy_models: bool = True,
    show_samples: int = 0,
) -> Dict:
    """Run ablation evaluation on a JSONL file containing source, target, and tamil_ref."""
    cfg = PipelineConfig(load_heavy_models=load_heavy_models)
    pipeline = MultilingualNLPPipeline(cfg)

    sources, targets, tamil_refs = [], [], []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                sources.append(row["source"])
                targets.append(row["target"])
                tamil_refs.append(row["tamil_ref"])

    corrected_sentences = []
    mt_normal = []
    mt_on_raw = []
    mt_on_corrected = []
    latencies = []

    for idx, src in enumerate(sources):
        # Full pipeline (with GEC + Glossary before MT)
        res_full = pipeline.run(
            text_input=src,
            target_language="ta",
            enable_tts=False,
            compare_with_baseline=True,
        )
        corrected_sentences.append(res_full.corrected_english)
        mt_on_corrected.append(res_full.translated_output)
        mt_normal.append(res_full.baseline_translation)
        latencies.append(res_full.latencies["total"])

        # Ablation: Translate raw uncorrected sentence with glossary protection (no GEC)
        pre_raw = pipeline.preprocessor.process(src, language_hint="en", mask_tokens=True)
        mt_raw = pipeline.translator.translate(
            pre_raw.masked_text,
            source_lang="en",
            target_lang="ta",
            protected_tokens=pre_raw.protected_tokens,
        )
        mt_on_raw.append(mt_raw.translated_text)

        if show_samples > 0 and idx < show_samples:
            print(f"\n--- Sample {idx + 1} ---")
            print(f"Raw Input   : {src}")
            print(f"GEC Output  : {res_full.corrected_english}")
            print(f"Target Ref  : {targets[idx]}")
            print(f"Normal MT   : {res_full.baseline_translation}")
            print(f"Our Project : {res_full.translated_output}")
            print(f"Tamil Ref   : {tamil_refs[idx]}")

    # Exact-match GEC precision/recall approximation when token-level ERRANT isn't forced
    exact_matches = sum(1 for c, t in zip(corrected_sentences, targets) if c.strip() == t.strip())
    approx_prec = exact_matches / max(len(targets), 1)
    approx_rec = approx_prec

    gain_metrics = compute_correction_gain(mt_on_raw, mt_on_corrected, tamil_refs)
    normal_bleu, normal_chrf = compute_corpus_bleu_chrf(mt_normal, tamil_refs)
    term_acc = compute_term_accuracy(mt_on_corrected, sources, pipeline.preprocessor.glossary)
    normal_term_acc = compute_term_accuracy(mt_normal, sources, pipeline.preprocessor.glossary)

    return {
        "num_samples": len(sources),
        "gec_exact_match": round(approx_prec, 4),
        "gec_f05_approx": compute_f05(approx_prec, approx_rec),
        "term_accuracy": term_acc,
        "normal_term_accuracy": normal_term_acc,
        "avg_latency_sec": round(sum(latencies) / max(len(latencies), 1), 4),
        "bleu_normal_mt": normal_bleu,
        "chrf_normal_mt": normal_chrf,
        "gain_vs_normal_bleu": round(gain_metrics["bleu_corrected"] - normal_bleu, 2),
        "gain_vs_normal_chrf": round(gain_metrics["chrf_corrected"] - normal_chrf, 2),
        **gain_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate pipeline & Correction Gain G")
    parser.add_argument("--dataset", default="data/student_gec_sample.jsonl")
    parser.add_argument("--dry-run", action="store_true", help="Skip heavy models for fast structural check")
    parser.add_argument("--show-samples", type=int, default=0, help="Print N sample comparisons")
    args = parser.parse_args()

    results = evaluate_dataset(
        Path(args.dataset),
        load_heavy_models=not args.dry_run,
        show_samples=args.show_samples,
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
