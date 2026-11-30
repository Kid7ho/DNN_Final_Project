"""
General-ability check: MMLU (0-shot) with lm-evaluation-harness.

The model is loaded with OUR loader (common.py), so the 4-bit setting and the
LoRA adapter are exactly the same as in eval_mcq.py, and then handed to lm-eval.

Usage
-----
python src/run_mmlu.py --model 1b --quant bf16
python src/run_mmlu.py --model 1b --quant 4bit
python src/run_mmlu.py --model 1b --quant 4bit --adapter adapters/1b/lora
python src/run_mmlu.py --model 1b --quant 4bit --limit 5        # quick check (5 questions per subject)

Output
------
outputs/mmlu/{tag}/metrics.json   overall MMLU accuracy + 4 subject groups
"""

import argparse
import json
import os
import time

from lm_eval.evaluator import simple_evaluate
from lm_eval.models.huggingface import HFLM

from common import load_model, load_tokenizer, run_tag

GROUPS = ["mmlu", "mmlu_humanities", "mmlu_social_sciences", "mmlu_stem", "mmlu_other"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["1b", "3b"], required=True)
    ap.add_argument("--quant", choices=["bf16", "4bit"], required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--limit", type=int, default=None, help="questions per subject (for quick tests)")
    ap.add_argument("--num_fewshot", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--out_dir", default="outputs/mmlu")
    args = ap.parse_args()

    tok = load_tokenizer(args.model, padding_side="left")
    model = load_model(args.model, args.quant, args.adapter)
    lm = HFLM(pretrained=model, tokenizer=tok, batch_size=args.batch_size)

    start = time.time()
    res = simple_evaluate(
        model=lm,
        tasks=["mmlu"],
        num_fewshot=args.num_fewshot,
        limit=args.limit,
        log_samples=False,
    )
    elapsed = time.time() - start

    # lm-eval reports subject groups under "groups" (newer) or "results" (older)
    scores = {}
    for source in (res.get("results", {}), res.get("groups", {})):
        for g in GROUPS:
            if g in source and "acc,none" in source[g]:
                scores[g] = {
                    "acc": source[g]["acc,none"],
                    "stderr": source[g].get("acc_stderr,none"),
                }

    tag = run_tag(args.model, args.quant, args.adapter)
    out_dir = os.path.join(args.out_dir, tag)
    os.makedirs(out_dir, exist_ok=True)
    metrics = {
        "tag": tag, "model": args.model, "quant": args.quant, "adapter": args.adapter,
        "num_fewshot": args.num_fewshot, "limit": args.limit,
        "scores": scores, "seconds": round(elapsed, 1),
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("=" * 70)
    print(f"[MMLU {tag}] {args.num_fewshot}-shot  limit={args.limit}  time={elapsed:.0f}s")
    for g in GROUPS:
        if g in scores:
            print(f"  {g:<22}: {scores[g]['acc']:.4f}")
    print(f"  saved to: {out_dir}/metrics.json")
    print("=" * 70)


if __name__ == "__main__":
    main()
