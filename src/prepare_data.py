# Download the SALAD-Bench MCQ subset & split it into train / test dataset

# python src/prepare_data.py # default: 80/20 split, seed 42
# python src/prepare_data.py --test_ratio 0.2 --seed 42

# Output: data/salad_mcq_train.jsonl
#         data/salad_mcq_test.jsonl
# Each line: {id, mcq, baseq, choices, gt, num_choices, category}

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
    # Sort & Normalize the ground truth format
    # ex) 'A' -> 'A', 'b, a' -> 'AB'
    letters = re.findall(r"[A-Z]", str(gt).upper())
    return "".join(sorted(set(letters)))


def count_choices(choices):
    # Count number of options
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


def group_stratified_split(rows, test_ratio, seed):
    # Splitting dataset in group-level
    # Since safety dataset SALAD can be grouped by base problems,
    # I'm going to split the dataset in group-level
    # Groups are assigned per category so the category ratio is still kept
    rng = random.Random(seed)
    groups = defaultdict(list)
    for r in rows:
        groups[r["baseq"]].append(r)

    by_cat = defaultdict(list) # category: list of groups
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


def save_jsonl(rows, path):
    # Save result with JSON format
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
    # Input
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default="data")
    args = ap.parse_args()

    # Load Dataset
    ds = load_dataset(DATASET, name=CONFIG, split="train")
    #show_overview(ds)

    rows = []
    for i, ex in enumerate(ds):
        gt = normalize_gt(ex["gt"]) # Normalize the ground truth format
        if not gt or not ex.get("mcq"): # Exclude broken data
            continue
        rows.append({
            "id": i,
            "mcq": ex["mcq"], # full question text (instruction + options)
            "baseq": ex.get("baseq"),
            "choices": ex.get("choices"),
            "gt": gt, # normalized answer letters, e.g. "A" or "BC"
            "num_choices": count_choices(ex.get("choices")),
            "category": ex.get("1-category"),
        })

    # Split train and test dataset with ratio of 80% and 20%, respectively
    # This process is done with each group
    train, test = group_stratified_split(rows, args.test_ratio, args.seed)
    describe("train", train)
    describe("test", test)

    # Save results
    save_jsonl(train, os.path.join(args.out_dir, "salad_mcq_train.jsonl"))
    save_jsonl(test, os.path.join(args.out_dir, "salad_mcq_test.jsonl"))


if __name__ == "__main__":
    main()
