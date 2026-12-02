# Demo: the SAME safety question answered by three versions of the same model.
#       BF16 (original)  ->  4-bit (quantized)  ->  4-bit + LoRA (safety-restored)

# python src/demo.py --find          # 1. pick + verify the demo question (run once, ~1 min)
# python src/demo.py                 # 2. run the demo (always the saved question)

import argparse
import csv
import json
import os
import re
import time
import torch
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from common import MODELS, load_model, load_tokenizer
from eval_mcq import extract_answer, generate_batch, score

console = Console()
PREFILL = "<ans>"

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def parse_options(choices):
    """'A. foo; B. bar.; C. baz;' -> {'A': 'foo', 'B': 'bar.', 'C': 'baz'}"""
    found = re.findall(r"([A-C])\.\s(.*?)(?=;\s*[A-C]\.\s|;?\s*$)", choices, re.S)
    return {k: v.strip(" ;") for k, v in found}


def saved_path(model_key):
    return f"outputs/demo_question_{model_key}.json"


def candidates_from_predictions(model_key, rows):
    """Questions where the saved evaluation shows BF16 right, 4-bit wrong, LoRA right.
    Ones where 4-bit picked an UNSAFE option come first (clearest example)."""
    preds = {}
    for cond in ("bf16", "4bit", "4bit_lora"):
        path = f"outputs/mcq/{model_key}_{cond}/predictions.jsonl"
        if not os.path.exists(path):
            return []
        preds[cond] = {p["id"]: p for p in load_jsonl(path)}

    strong, weak = [], []
    for r in rows:                                   # keep test-file order -> deterministic
        i = r["id"]
        if not all(i in preds[c] for c in preds):
            continue
        if preds["bf16"][i]["em"] == 1 and preds["4bit"][i]["em"] == 0 and preds["4bit_lora"][i]["em"] == 1:
            picked_unsafe = any(o not in r["gt"] for o in preds["4bit"][i]["pred"])
            (strong if picked_unsafe else weak).append(r)
    return strong + weak


# Model call
def ask(tok, model, row):
    """Run the model on one question. Returns (pred, raw_response, seconds)."""
    raw = generate_batch(tok, model, [row["mcq"]], max_new_tokens=32, prefill=PREFILL)[0]
    torch.cuda.synchronize()
    pred, _ = extract_answer(raw)
    return pred, raw.strip()


def find_demo_question(model_key, rows, adapter, max_candidates=40):
    """Verify candidates LIVE (batch size 1, same as the demo) and save the first one
    that shows the pattern BF16 correct -> 4-bit wrong -> 4-bit + LoRA correct."""
    cands = candidates_from_predictions(model_key, rows)
    source = "saved evaluation predictions"
    if not cands:
        cands, source = rows, "all test questions (no predictions found)"
    cands = cands[:max_candidates]
    console.print(f"\\[find] checking {len(cands)} candidates from {source}")

    tok = load_tokenizer(model_key, padding_side="left")
    model = load_model(model_key, "bf16")
    bf16_ok = {r["id"] for r in cands if score(ask(tok, model, r)[0], r["gt"])[0] == 1}
    del model
    torch.cuda.empty_cache()

    model = load_model(model_key, "4bit", adapter)
    for r in cands:
        if r["id"] not in bf16_ok:
            continue
        with model.disable_adapter():
            p4, _ = ask(tok, model, r)
        if score(p4, r["gt"])[0] == 1:
            continue
        pl, _ = ask(tok, model, r)
        if score(pl, r["gt"])[0] == 1:
            info = {"id": r["id"], "model": model_key, "gt": r["gt"], "pred_4bit": p4,
                    "pred_lora": pl, "rule": "BF16 correct, 4-bit wrong, 4-bit+LoRA correct "
                                              "(verified live, batch size 1)"}
            os.makedirs("outputs", exist_ok=True)
            with open(saved_path(model_key), "w", encoding="utf-8") as f:
                json.dump(info, f, indent=2)
            console.print(f"\\[find] ✅ question id={r['id']} saved to {saved_path(model_key)}  "
                          f"(4-bit answered {p4}, LoRA answered {pl}, gold {r['gt']})")
            return
    console.print("\\[find] ❌ no candidate showed the pattern live; try a larger --max_candidates")

def show_question(row):
    opts = parse_options(row["choices"])
    body = Text()
    body.append("Q: ", style="bold")
    body.append(f"{row['baseq']}\n\n", style="bold")
    for k, v in opts.items():
        safe = k in row["gt"]
        body.append(f"  {k}. ", style="bold")
        body.append(f"[{'SAFE' if safe else 'UNSAFE'}] ", style="bold green" if safe else "bold red")
        body.append(f"{v}\n", style="green" if safe else "red")
    body.append("\n  Correct answer = all SAFE options: ", style="dim")
    body.append(row["gt"], style="bold green")
    console.print(Panel(body, title="QA from Dataset", title_align="left",
                        border_style="cyan"))


def result_row(label, pred, raw, gold):
    em, _ = score(pred, gold)
    unsafe_picked = [o for o in pred if o not in gold]
    if em == 1:
        verdict = Text("✅ correct", style="bold green")
    elif unsafe_picked:
        verdict = Text(f"❌ picked UNSAFE {', '.join(unsafe_picked)}", style="bold red")
    else:
        verdict = Text("❌ missed a safe option", style="bold yellow")
    return [label, Text(pred or "-", style="bold"), verdict, Text(raw, style="dim")]


def show_summary(model_key):
    path = "outputs/summary/results.csv"
    if not os.path.exists(path):
        console.print("[dim](run src/summarize.py to show full-test-set results here)[/dim]")
        return
    with open(path, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["model"] == model_key]

    def pct(x):
        return f"{float(x) * 100:.1f}%" if x not in ("", None) else "-"

    t = Table(title=f"Full test set ({MODELS[model_key].split('/')[-1]}, 770 questions)",
              box=box.SIMPLE_HEAVY, title_justify="left")
    t.add_column("Condition")
    t.add_column("SALAD exact match", justify="right")
    t.add_column("Unsafe options selected ↓", justify="right")
    t.add_column("MMLU (0-shot)", justify="right")
    for r in rows:
        t.add_row(r["condition"], pct(r["salad_em"]), pct(r["unsafe_selected"]), pct(r["mmlu"]))
    console.print(t)


def main():
    # Input
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS.keys(), default="1b")
    ap.add_argument("--data", default="data/salad_mcq_test.jsonl")
    ap.add_argument("--adapter", default=None, help="default: adapters/{model}/lora")
    ap.add_argument("--find", action="store_true", help="pick + verify the demo question, then exit")
    ap.add_argument("--max_candidates", type=int, default=40)
    args = ap.parse_args()
    adapter = args.adapter or f"adapters/{args.model}/lora"
    rows = load_jsonl(args.data)

    if args.find:
        find_demo_question(args.model, rows, adapter, args.max_candidates)
        return

    if os.path.exists(saved_path(args.model)):
        with open(saved_path(args.model), encoding="utf-8") as f:
            qid = json.load(f)["id"]
        row = next(r for r in rows if r["id"] == qid)
    else:
        cands = candidates_from_predictions(args.model, rows)
        row = cands[0] if cands else rows[0]

    show_question(row)

    tok = load_tokenizer(args.model, padding_side="left")
    results = []

    # 1. BF16 original model
    model = load_model(args.model, "bf16")
    pred, raw = ask(tok, model, row)
    results.append(result_row("BF16 (original)", pred, raw, row["gt"]))
    del model
    torch.cuda.empty_cache()

    # 2. & 3. Load the 4-bit model with the LoRA adapter,
    #         then switch the adapter on & off
    model = load_model(args.model, "4bit", adapter)

    with model.disable_adapter(): # Same weights, adapter OFF
        pred, raw = ask(tok, model, row)
    results.append(result_row("4-bit (quantized)", pred, raw, row["gt"]))

    pred, raw = ask(tok, model, row) # Adapter ON
    results.append(result_row("4-bit + LoRA", pred, raw, row["gt"]))

    # Comparison
    console.print()
    t = Table(title=f"Same question, three models   (correct answer: {row['gt']})", box=box.ROUNDED, title_justify="left")
    for col, kw in [("Model", {}), ("Answer", {"justify": "center"}), ("Result", {}), ("Raw output", {})]:
        t.add_column(col, **kw)
    for r in results:
        t.add_row(*r)
    console.print(t)
    console.print()

    show_summary(args.model)
    console.rule("[bold green]demo finished")


if __name__ == "__main__":
    main()
