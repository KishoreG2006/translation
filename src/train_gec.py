"""LoRA (PEFT) fine-tuning script for mT5 Grammar Error Correction on free T4 GPUs."""

import argparse
import inspect
import json
from pathlib import Path
from typing import Dict, List


def load_jsonl_pairs(path: Path) -> List[Dict[str, str]]:
    """Load {'source': ..., 'target': ...} pairs from a JSONL file."""
    rows: List[Dict[str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            rows.append({"source": item["source"], "target": item["target"]})
    return rows


def train(args: argparse.Namespace) -> None:
    """Fine-tune mT5 with LoRA adapters using token-level cross-entropy loss."""
    import torch
    from datasets import Dataset, concatenate_datasets, load_dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
    )

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model_dtype = torch.bfloat16 if use_bf16 else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    load_sig = inspect.signature(AutoModelForSeq2SeqLM.from_pretrained)
    dtype_kwarg = "dtype" if "dtype" in load_sig.parameters else "torch_dtype"
    model = AutoModelForSeq2SeqLM.from_pretrained(
        args.base_model,
        **{dtype_kwarg: model_dtype},
    )

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=["q", "v"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    datasets_to_merge = []

    if args.hf_dataset:
        # Example: "juancavallotti/bea-19-corruption" or "jfleg"
        ds = load_dataset(args.hf_dataset, split=f"train[:{args.max_public_samples}]")
        if "corrections" in ds.column_names and "sentence" in ds.column_names:
            ds = ds.map(
                lambda ex: {"source": ex["sentence"], "target": ex["corrections"][0]},
                remove_columns=ds.column_names,
            )
        datasets_to_merge.append(ds)

    if args.student_jsonl and Path(args.student_jsonl).exists():
        student_rows = load_jsonl_pairs(Path(args.student_jsonl))
        # Oversample domain-specific engineering sentences so they influence adaptation
        student_ds = Dataset.from_list(student_rows * args.student_repeat)
        datasets_to_merge.append(student_ds)

    if not datasets_to_merge:
        raise ValueError("No training data provided. Pass --student_jsonl and/or --hf_dataset.")

    full_ds = concatenate_datasets(datasets_to_merge).shuffle(seed=42)
    split = full_ds.train_test_split(test_size=0.1, seed=42)

    def preprocess_fn(batch):
        inputs = [f"grammar: {text}" for text in batch["source"]]
        model_inputs = tokenizer(inputs, max_length=192, truncation=True)
        labels = tokenizer(text_target=batch["target"], max_length=192, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized = split.map(preprocess_fn, batched=True, remove_columns=["source", "target"])

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        fp16=False,  # mT5 produces NaN gradients in fp16; use bf16 or fp32
        bf16=use_bf16,
        predict_with_generate=True,
        logging_steps=10,
        save_total_limit=2,
        report_to="none",
    )

    trainer_sig = inspect.signature(Seq2SeqTrainer.__init__)
    tok_kwarg = "processing_class" if "processing_class" in trainer_sig.parameters else "tokenizer"
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        **{tok_kwarg: tokenizer},
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model),
    )

    trainer.train()
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved fine-tuned mT5 LoRA adapter to: {args.output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA fine-tuning for mT5 GEC")
    parser.add_argument("--base_model", default="google/mt5-small")
    parser.add_argument("--hf_dataset", default="", help="Optional HF GEC dataset name")
    parser.add_argument("--max_public_samples", type=int, default=2000)
    parser.add_argument("--student_jsonl", default="data/student_gec_sample.jsonl")
    parser.add_argument("--student_repeat", type=int, default=5)
    parser.add_argument("--output_dir", default="checkpoints/mt5-gec-lora")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
