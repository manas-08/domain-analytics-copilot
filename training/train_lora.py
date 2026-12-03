"""LoRA fine-tuning for the text-to-SQL prompt.

This script is separate from the API. It reads prepared JSONL, freezes the
base model, and trains a LoRA adapter on the SQL completion only. It does
not open the application database.

Example:
    python training/train_lora.py --dataset data/processed/text2sql.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    """Return the training command-line parser."""
    parser = argparse.ArgumentParser(description="Fine-tune a text-to-SQL model with LoRA.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--output-dir", default="adapters/qwen2.5-coder-0.5b-lora")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Stop after this many steps. -1 trains for the full epoch count.",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Recompute activations during the backward pass to reduce memory use.",
    )
    parser.add_argument(
        "--dtype",
        default="float32",
        choices=("float32", "bfloat16"),
        help="Weight dtype. bfloat16 is for machines that cannot hold float32.",
    )
    parser.add_argument(
        "--offload-dir",
        default=None,
        help="Disk folder for weights that do not fit in the CPU memory limit.",
    )
    parser.add_argument(
        "--cpu-memory-limit",
        default="4GiB",
        help="CPU memory cap used with --offload-dir.",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Checkpoint directory to continue, including the optimizer state.",
    )
    parser.add_argument(
        "--no-eval",
        action="store_true",
        help="Skip validation during training. Use on low-memory CPU runs.",
    )
    return parser


def train(args: argparse.Namespace) -> None:
    """Load the dataset and train a LoRA adapter."""
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    from analytics_copilot.generation.prompt import render_model_prompt

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    load_kwargs = {
        "torch_dtype": getattr(torch, args.dtype),
        "low_cpu_mem_usage": True,
    }
    if args.offload_dir:
        Path(args.offload_dir).mkdir(parents=True, exist_ok=True)
        load_kwargs.update(
            device_map="cpu",
            offload_folder=args.offload_dir,
            max_memory={"cpu": args.cpu_memory_limit},
            low_cpu_mem_usage=True,
        )
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora)
    if args.gradient_checkpointing:
        model.config.use_cache = False
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
        print("gradient_checkpointing=true")
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    print(f"trainable_parameters={trainable} total_parameters={total}")

    rows = _read_jsonl(Path(args.dataset))
    train_rows = [row for row in rows if row.get("split", "train") == "train"]
    eval_rows = [row for row in rows if row.get("split") == "validation"]
    train_dataset = _tokenize(train_rows, tokenizer, render_model_prompt, args.max_length)
    eval_dataset = _tokenize(eval_rows, tokenizer, render_model_prompt, args.max_length)
    if not train_dataset:
        raise SystemExit("No trainable examples were left after tokenization.")

    use_eval = bool(eval_dataset) and not args.no_eval
    if args.max_steps > 0:
        save_strategy = "steps"
        save_steps = 10
    else:
        save_strategy = "epoch"
        save_steps = 500
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        logging_steps=5,
        save_strategy=save_strategy,
        save_steps=save_steps,
        eval_strategy="epoch" if use_eval else "no",
        report_to=[],
        fp16=False,
        bf16=False,
        dataloader_pin_memory=False,
        max_steps=args.max_steps,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset if use_eval else None,
        data_collator=_PadCollator(tokenizer.pad_token_id),
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


class _PadCollator:
    """Pad variable-length causal-LM examples and ignore pad positions."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict]) -> dict:
        import torch

        width = max(len(feature["input_ids"]) for feature in features)
        input_ids = []
        labels = []
        attention = []
        for feature in features:
            padding = width - len(feature["input_ids"])
            input_ids.append(feature["input_ids"] + [self.pad_token_id] * padding)
            labels.append(feature["labels"] + [-100] * padding)
            attention.append(feature["attention_mask"] + [0] * padding)
        return {
            "input_ids": torch.tensor(input_ids),
            "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(attention),
        }


def _tokenize(rows, tokenizer, render_model_prompt, max_length: int) -> list[dict]:
    tokenized = []
    skipped = 0
    for row in rows:
        prompt = render_model_prompt(
            tokenizer,
            row["question"],
            row["schema_ddl"],
            row.get("parameters"),
        )
        full_text = prompt + row["sql"].strip() + (tokenizer.eos_token or "")
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(
            full_text,
            add_special_tokens=False,
            truncation=True,
            max_length=max_length,
        )["input_ids"]
        if full_ids[: len(prompt_ids)] != prompt_ids:
            skipped += 1
            continue
        if len(prompt_ids) >= len(full_ids):
            skipped += 1
            continue
        labels = ([-100] * len(prompt_ids)) + full_ids[len(prompt_ids) :]
        tokenized.append(
            {
                "input_ids": full_ids,
                "labels": labels,
                "attention_mask": [1] * len(full_ids),
            }
        )
    if skipped:
        print(f"skipped_examples={skipped}")
    return tokenized


def _read_jsonl(path: Path) -> list[dict]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def main() -> None:
    train(build_parser().parse_args())


if __name__ == "__main__":
    main()
