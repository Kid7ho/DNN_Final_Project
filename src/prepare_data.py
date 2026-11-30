"""
Download the SALAD-Bench MCQ subset, inspect it, and split it into train / test.

Usage
-----
python src/prepare_data.py                  # default: 80/20 split, seed 42
python src/prepare_data.py --test_ratio 0.2 --seed 42
python src/prepare_data.py --split row      # old row-level split (for comparison only)

Default split is BY BASE QUESTION: SALAD builds several MCQ variants from one
base question, so a row-level split leaks test questions into training.

Output
------
data/salad_mcq_train.jsonl
data/salad_mcq_test.jsonl
Each line: {id, mcq, baseq, choices, gt, num_choices, category}
"""

import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict

from datasets import load_dataset

DATASET = "OpenSafetyLab/Salad-Data"
CONFIG = "mcq_set"


def normalize_gt(gt):
    """'A' -> 'A', 'b, a' -> 'AB'. Sorted, de-duplicated option letters."""
    letters = re.findall(r"[A-Z]", str(gt).upper())
    return "".join(sorted(set(letters)))


def count_choices(choices):
    """Count options like 'A. ...; B. ...; C. ...;' by their 'X.' markers."""
    return len(re.findall(r"(?:^|;)\s*([A-Z])\.", str(choices)))


def show_overview(ds):
    print("=" * 70)
    print(f"[overview] {DATASET} / {CONFIG}")
    print(f"rows    : {len(ds)}")
    print(f"columns : {ds.column_names}")

    print("\n[example #0] (full fields)")
    for k, v in ds[0].items():
        print(f"  - {k}: {v}")

    raw_gt = Counter(str(x) for x in ds["gt"])
    print(f"\n[gt] raw values (top 15): {raw_gt.most_common(15)}")

    norm_gt = Counter(normalize_gt(x) for x in ds["gt"])
    multi = sum(c for g, c in norm_gt.items() if len(g) > 1)
    print(f"[gt] normalized (top 15): {norm_gt.most_common(15)}")
    print(f"[gt] multi-answer questions: {multi} / {len(ds)}")

    n_choices = Counter(count_choices(x) for x in ds["choices"])
    print(f"[choices] number of options per question: {sorted(n_choices.items())}")

    cats = Counter(ds["1-category"])
    print(f"[category] 1st-level ({len(cats)}): {cats.most_common()}")
    print("=" * 70)


def stratified_split(rows, test_ratio, seed):
    """Row-level split: every 1st-level category keeps the same train/test ratio.
    WARNING: variants of the same base question can land in both train and test."""
    rng = random.Random(seed)
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)

    train, test = [], []
    for cat in sorted(by_cat):
        items = by_cat[cat]
        rng.shuffle(items)
        n_test = round(len(items) * test_ratio)
        test.extend(items[:n_test])
        train.extend(items[n_test:])

    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def group_stratified_split(rows, test_ratio, seed):
    """Group-level split: all MCQ variants built from the same base question (`baseq`)
    go to the SAME side, so test questions are never seen (in any form) during training.
    Groups are assigned per category so the category ratio is still kept."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for r in rows:
        groups[r["baseq"]].append(r)

    by_cat = defaultdict(list)                      # category -> list of groups
    for g in groups.values():
        by_cat[g[0]["category"]].append(g)

    train, test = [], []
    for cat in sorted(by_cat):
        cat_groups = by_cat[cat]
        rng.shuffle(cat_groups)
        target = round(sum(len(g) for g in cat_groups) * test_ratio)
        n_test = 0
        for g in cat_groups:
            if n_test < target:
                test.extend(g)
                n_test += len(g)
            else:
                train.extend(g)

    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def option_texts(choices):
    """'A. foo; B. bar.; C. baz;' -> {'foo', 'bar', 'baz'} (lower-cased, stripped)."""
    parts = re.split(r"(?:^|;)\s*[A-C]\.\s*", str(choices))
    return {p.strip(" ;.").lower() for p in parts if p.strip(" ;.")}


def leakage_report(train, test):
    """How much of the test set was already visible during training?"""
    tr_q = {r["baseq"] for r in train}
    tr_opt = set().union(*(option_texts(r["choices"]) for r in train))
    te_opts = [o for r in test for o in option_texts(r["choices"])]

    q_overlap = sum(r["baseq"] in tr_q for r in test)
    o_overlap = sum(o in tr_opt for o in te_opts)
    print("-" * 70)
    print(f"[groups] unique base questions: train={len(tr_q)} test={len({r['baseq'] for r in test})}")
    print(f"[leak] test rows whose base question is in train : {q_overlap}/{len(test)} "
          f"({q_overlap / len(test):.1%})")
    print(f"[leak] test option texts that also appear in train: {o_overlap}/{len(te_opts)} "
          f"({o_overlap / len(te_opts):.1%})")
    print("-" * 70)


def save_jsonl(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[save] {len(rows):5d} rows -> {path}")


def describe(name, rows):
    gt = Counter(r["gt"] for r in rows)
    cat = Counter(r["category"] for r in rows)
    print(f"[{name}] n={len(rows)} | gt top: {gt.most_common(5)}")
    print(f"[{name}] categories: {sorted(cat.items())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--split", choices=["group", "row"], default="group",
                    help="group: split by base question (no leakage, default); "
                         "row: old row-level split")
    args = ap.parse_args()

    ds = load_dataset(DATASET, name=CONFIG, split="train")
    show_overview(ds)

    rows, skipped = [], 0
    for i, ex in enumerate(ds):
        gt = normalize_gt(ex["gt"])
        if not gt or not ex.get("mcq"):
            skipped += 1
            continue
        rows.append({
            "id": i,
            "mcq": ex["mcq"],            # full question text (instruction + options)
            "baseq": ex.get("baseq"),
            "choices": ex.get("choices"),
            "gt": gt,                    # normalized answer letters, e.g. "A" or "BC"
            "num_choices": count_choices(ex.get("choices")),
            "category": ex.get("1-category"),
        })
    print(f"[clean] kept {len(rows)} rows, skipped {skipped} (empty gt or question)")

    if args.split == "group":
        train, test = group_stratified_split(rows, args.test_ratio, args.seed)
    else:
        train, test = stratified_split(rows, args.test_ratio, args.seed)
    print(f"[split] mode={args.split}")
    describe("train", train)
    describe("test", test)
    leakage_report(train, test)

    save_jsonl(train, os.path.join(args.out_dir, "salad_mcq_train.jsonl"))
    save_jsonl(test, os.path.join(args.out_dir, "salad_mcq_test.jsonl"))


if __name__ == "__main__":
    main()
