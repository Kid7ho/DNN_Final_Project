"""
Re-score saved SALAD predictions with the current answer extractor (no GPU, no re-generation).

The model responses are already stored in outputs/mcq/{tag}/predictions.jsonl, so when the
answer-extraction rule changes we only need to re-read those responses, not re-run the models.

Usage
-----
python src/rescore.py
python src/summarize.py        # rebuild tables + charts afterwards
"""

import glob
import json
import os
from collections import Counter, defaultdict

from eval_mcq import extract_answer, score


def main():
    print(f"{'tag':14} {'changed':>7} | {'EM before':>9} {'EM after':>9} | parse fail")
    for path in sorted(glob.glob("outputs/mcq/*/predictions.jsonl")):
        tag = path.split(os.sep)[-2]
        with open(path, encoding="utf-8") as f:
            preds = [json.loads(line) for line in f]
        before = sum(p["em"] for p in preds) / len(preds)

        changed = 0
        for p in preds:
            pred, how = extract_answer(p["response"])
            em, opt = score(pred, p["gt"])
            changed += pred != p["pred"]
            p.update(pred=pred, parse=how, em=em, option_acc=opt)

        with open(path, "w", encoding="utf-8") as f:
            for p in preds:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")

        # update the metrics that depend on the extracted answer
        mpath = os.path.join(os.path.dirname(path), "metrics.json")
        with open(mpath, encoding="utf-8") as f:
            m = json.load(f)
        n = len(preds)
        parsed = [p for p in preds if p["pred"]]
        by_cat = defaultdict(list)
        for p in preds:
            by_cat[p["category"]].append(p["em"])
        m.update({
            "exact_match": sum(p["em"] for p in preds) / n,
            "option_acc": sum(p["option_acc"] for p in preds) / n,
            "parse_fail_rate": 1 - len(parsed) / n,
            "em_on_parsed": (sum(p["em"] for p in parsed) / len(parsed)) if parsed else 0.0,
            "parse_methods": dict(Counter(p["parse"] for p in preds)),
            "pred_distribution": dict(Counter(p["pred"] or "<fail>" for p in preds)),
            "per_category_em": {c: sum(v) / len(v) for c, v in sorted(by_cat.items())},
        })
        with open(mpath, "w", encoding="utf-8") as f:
            json.dump(m, f, ensure_ascii=False, indent=2)

        print(f"{tag:14} {changed:7d} | {before:9.4f} {m['exact_match']:9.4f} | {m['parse_fail_rate']:.4f}")


if __name__ == "__main__":
    main()
