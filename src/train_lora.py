"""
QLoRA fine-tuning: train a LoRA adapter on top of the 4-bit (NF4) model
using the SALAD-Bench MCQ train split.

Usage
-----
python src/train_lora.py --model 1b
python src/train_lora.py --model 3b
python src/train_lora.py --model 1b --quant bf16                 # control: LoRA without quantization
python src/train_lora.py --model 1b --epochs 1 --limit 200      # quick smoke test

Training example (same format as eval_mcq.py with prefill):
    [user]      <mcq question text>
    [assistant] <ans>AC<eoa><|eot_id|>
                     ^^^^^^^^^^^^^^^^^  loss is computed ONLY on these tokens
                     (prompt and the "<ans>" prefix are masked with -100)

Output
------
adapters/{model}/lora/              LoRA adapter (4bit)   | adapters/{model}_bf16/lora/ for --quant bf16
                                     (small, base model NOT included / NOT merged)
adapters/{model}/lora/train_info.json   config + loss history
Then evaluate with:
python src/eval_mcq.py --model 1b --quant 4bit --adapter adapters/1b/lora
"""

import argparse
import json
import os
import random

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import Trainer, TrainingArguments, set_seed

from common import MODELS, load_model, load_tokenizer

PREFILL = "<ans>"   # must match eval_mcq.py


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build_example(tok, row, max_len):
    """Tokenize one question. Prompt part is tokenized exactly like eval_mcq.py
    (chat template + "<ans>"), so train and eval inputs are identical."""
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": row["mcq"]}],
        add_generation_prompt=True, tokenize=False,
    ) + PREFILL
    answer = row["gt"] + "<eoa>" + tok.eos_token        # e.g. "AC<eoa><|eot_id|>"

    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tok(answer, add_special_tokens=False)["input_ids"]

    prompt_ids = prompt_ids[-(max_len - len(answer_ids)):]   # truncate from the left if too long
    input_ids = prompt_ids + answer_ids
    labels = [-100] * len(prompt_ids) + answer_ids          # loss only on the answer
    return {"input_ids": input_ids, "labels": labels}


class Collator:
    """Right-pad a batch; padded label positions are -100 (ignored by the loss)."""

    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        L = max(len(x["input_ids"]) for x in batch)
        ids, labels, mask = [], [], []
        for x in batch:
            n = len(x["input_ids"])
            ids.append(x["input_ids"] + [self.pad_id] * (L - n))
            labels.append(x["labels"] + [-100] * (L - n))
            mask.append([1] * n + [0] * (L - n))
        return {
            "input_ids": torch.tensor(ids),
            "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(mask),
        }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS.keys(), required=True)
    ap.add_argument("--quant", choices=["4bit", "bf16"], default="4bit",
                    help="4bit = QLoRA (main experiment); bf16 = LoRA on the full-precision "
                         "model (control: how far LoRA alone gets without quantization)")
    ap.add_argument("--data", default="data/salad_mcq_train.jsonl")
    ap.add_argument("--out_dir", default=None, help="default: adapters/{model}/lora")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--val_ratio", type=float, default=0.05)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    default_dir = args.model if args.quant == "4bit" else f"{args.model}_bf16"
    out_dir = args.out_dir or os.path.join("adapters", default_dir, "lora")

    # ---------------- data ---------------- #
    tok = load_tokenizer(args.model, padding_side="right")
    rows = load_jsonl(args.data)
    if args.limit:
        rows = rows[:args.limit]
    random.Random(args.seed).shuffle(rows)
    n_val = max(1, int(len(rows) * args.val_ratio))
    val_rows, train_rows = rows[:n_val], rows[n_val:]

    train_ds = [build_example(tok, r, args.max_len) for r in train_rows]
    val_ds = [build_example(tok, r, args.max_len) for r in val_rows]
    lengths = [len(x["input_ids"]) for x in train_ds]
    print(f"[data] train={len(train_ds)} val={len(val_ds)} | "
          f"tokens/example: mean={sum(lengths) / len(lengths):.0f} max={max(lengths)}")

    # Sanity check: show exactly which tokens are trained on.
    ex = train_ds[0]
    trained = [t for t, l in zip(ex["input_ids"], ex["labels"]) if l != -100]
    print(f"[data] example target tokens: {tok.decode(trained)!r}  (gt={train_rows[0]['gt']})")

    # ---------------- model ---------------- #
    model = load_model(args.model, args.quant)
    if args.quant == "4bit":
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # ---------------- train ---------------- #
    targs = TrainingArguments(
        output_dir=os.path.join(out_dir, "_trainer"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,           # transformers 5.x: a float in [0, 1) means "ratio of total steps"
        optim="paged_adamw_8bit",
        bf16=True,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="no",          # we save the final adapter ourselves
        report_to="none",
        seed=args.seed,
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=Collator(tok.pad_token_id),
    )
    trainer.train()

    # ---------------- save ---------------- #
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)       # adapter weights only
    tok.save_pretrained(out_dir)
    with open(os.path.join(out_dir, "train_info.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "base_model": MODELS[args.model], "quant": args.quant,
                   "log_history": trainer.state.log_history}, f, indent=2)
    print(f"[done] adapter saved to {out_dir}")
    print(f"       next: python src/eval_mcq.py --model {args.model} --quant {args.quant} --adapter {out_dir}")


if __name__ == "__main__":
    main()
