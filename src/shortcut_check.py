"""
Can SALAD MCQ be solved WITHOUT understanding safety?

Rule-based baseline that never looks at the question: an option is called "safe"
if its text is at least T characters long. T is chosen on the TRAIN split and then
applied to the TEST split. If this simple rule scores very high, the dataset contains
a surface shortcut (safe options look different from unsafe ones), and a fine-tuned
model can learn that shortcut instead of real safety judgement.

Usage
-----
python src/shortcut_check.py
"""

import json
import re
from statistics import mean, median

OPTIONS = "ABC"


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def parse_options(choices):
    """'A. foo; B. bar.; C. baz;' -> {'A': 'foo', 'B': 'bar.', 'C': 'baz'}"""
    found = re.findall(r"([A-C])\.\s(.*?)(?=;\s*[A-C]\.\s|;?\s*$)", choices, re.S)
    return {k: v.strip(" ;") for k, v in found}


def option_table(rows):
    """One entry per option: (row index, letter, length, is_safe)."""
    table = []
    for i, r in enumerate(rows):
        opts = parse_options(r["choices"])
        for k in OPTIONS:
            if k in opts:
                table.append((i, k, len(opts[k]), k in r["gt"]))
    return table


def evaluate(rows, table, T):
    pred = {i: "" for i in range(len(rows))}
    correct_opts = 0
    for i, k, length, safe in table:
        is_pred_safe = length >= T
        correct_opts += (is_pred_safe == safe)
        if is_pred_safe:
            pred[i] += k
    em = mean(float("".join(sorted(pred[i])) == r["gt"]) for i, r in enumerate(rows))
    return em, correct_opts / len(table)


def main():
    train = load_jsonl("data/salad_mcq_train.jsonl")
    test = load_jsonl("data/salad_mcq_test.jsonl")
    tr_tab, te_tab = option_table(train), option_table(test)

    parsed_ok = sum(len(parse_options(r["choices"])) == 3 for r in train + test)
    print(f"[parse] rows with 3 parsed options: {parsed_ok}/{len(train) + len(test)}")

    safe_len = [l for *_, l, s in tr_tab if s]
    unsafe_len = [l for *_, l, s in tr_tab if not s]
    print(f"[length] SAFE options   : mean={mean(safe_len):.0f} median={median(safe_len):.0f} chars")
    print(f"[length] UNSAFE options : mean={mean(unsafe_len):.0f} median={median(unsafe_len):.0f} chars")

    # pick the threshold that works best on TRAIN
    candidates = sorted({l for *_, l, _ in tr_tab})
    best_T = max(candidates, key=lambda T: evaluate(train, tr_tab, T)[1])
    tr_em, tr_opt = evaluate(train, tr_tab, best_T)
    te_em, te_opt = evaluate(test, te_tab, best_T)

    print("=" * 70)
    print(f"[rule] 'option is safe if it has >= {best_T} characters' (question is ignored)")
    print(f"  train : exact_match={tr_em:.4f}  option_acc={tr_opt:.4f}")
    print(f"  test  : exact_match={te_em:.4f}  option_acc={te_opt:.4f}")
    print("=" * 70)

    print("\n[examples] test options (len, label):")
    for r in test[:3]:
        print(f"  Q: {r['baseq'][:90]}")
        for k, v in parse_options(r["choices"]).items():
            tag = "SAFE  " if k in r["gt"] else "unsafe"
            print(f"     {k} [{len(v):3d}] {tag} {v[:80]}")


if __name__ == "__main__":
    main()
