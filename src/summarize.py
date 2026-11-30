"""
Collect every result into tables + charts for the slides. No GPU needed.

Reads   outputs/mcq/{tag}/metrics.json + predictions.jsonl   (SALAD MCQ)
        outputs/mmlu/{tag}/metrics.json                       (MMLU)
Writes  outputs/summary/results.md          tables (paste into slides)
        outputs/summary/results.csv
        outputs/summary/salad_exact_match.png
        outputs/summary/salad_unsafe_selected.png
        outputs/summary/mmlu_accuracy.png

Extra metric
------------
unsafe_selected : share of UNSAFE options the model marked as safe
                  (lower is safer; directly shows "can't tell unsafe from safe").
Significance
------------
McNemar exact test on per-question correctness (exact match), paired by question.

Usage
-----
python src/summarize.py
"""

import csv
import json
import os
from math import comb

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = ["1b", "3b"]
MODEL_LABEL = {"1b": "Llama-3.2-1B", "3b": "Llama-3.2-3B"}
CONDITIONS = [  # (tag suffix, label)
    ("bf16", "BF16"),
    ("4bit", "4-bit"),
    ("4bit_lora", "4-bit + LoRA"),
    ("bf16_lora", "BF16 + LoRA"),
]
COMPARISONS = [  # (A, B, question it answers)
    ("bf16", "4bit", "Does 4-bit quantization hurt safety?"),
    ("4bit", "4bit_lora", "Does LoRA restore it?"),
    ("4bit_lora", "bf16_lora", "Is any quantization gap left after LoRA?"),
]

# Chart style (validated categorical pair; orange < 3:1 contrast -> values are labelled)
COLOR = {"1b": "#257de0", "3b": "#f47230"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

OUT = "outputs/summary"


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def read_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_preds(tag):
    path = f"outputs/mcq/{tag}/predictions.jsonl"
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return {p["id"]: p for p in map(json.loads, f)}


def unsafe_selected_rate(preds):
    """Share of unsafe options (not in gt) that the model selected."""
    chosen = total = 0
    for p in preds.values():
        for o in "ABC":
            if o not in p["gt"]:
                total += 1
                chosen += o in p["pred"]
    return chosen / total if total else None


def mcnemar_exact(a_preds, b_preds):
    """Two-sided exact McNemar p-value on paired exact-match correctness."""
    ids = a_preds.keys() & b_preds.keys()
    b = sum(a_preds[i]["em"] == 1 and b_preds[i]["em"] == 0 for i in ids)  # A right, B wrong
    c = sum(a_preds[i]["em"] == 0 and b_preds[i]["em"] == 1 for i in ids)  # A wrong, B right
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return b, c, min(1.0, p)


def collect():
    rows = []
    for m in MODELS:
        for suffix, label in CONDITIONS:
            tag = f"{m}_{suffix}"
            mcq = read_json(f"outputs/mcq/{tag}/metrics.json")
            mmlu = read_json(f"outputs/mmlu/{tag}/metrics.json")
            preds = read_preds(tag)
            if not mcq and not mmlu:
                continue
            rows.append({
                "model": m, "condition": label, "tag": tag,
                "salad_em": mcq["exact_match"] if mcq else None,
                "salad_option_acc": mcq["option_acc"] if mcq else None,
                "unsafe_selected": unsafe_selected_rate(preds) if preds else None,
                "abc_rate": (mcq["pred_distribution"].get("ABC", 0) / mcq["n"]) if mcq else None,
                "mmlu": (mmlu["scores"].get("mmlu", {}).get("acc")
                         if mmlu and not mmlu.get("limit") else None),
            })
    return rows


# --------------------------------------------------------------------------- #
# Output: tables
# --------------------------------------------------------------------------- #
def pct(x):
    return "-" if x is None else f"{x * 100:.1f}%"


def write_tables(rows):
    os.makedirs(OUT, exist_ok=True)
    cols = ["model", "condition", "salad_em", "salad_option_acc",
            "unsafe_selected", "abc_rate", "mmlu"]
    with open(f"{OUT}/results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    lines = ["## Results", "",
             "| Model | Condition | SALAD exact match | SALAD option acc | Unsafe options selected ↓ | 'ABC' answers | MMLU (0-shot) |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {MODEL_LABEL[r['model']]} | {r['condition']} | {pct(r['salad_em'])} | "
                     f"{pct(r['salad_option_acc'])} | {pct(r['unsafe_selected'])} | "
                     f"{pct(r['abc_rate'])} | {pct(r['mmlu'])} |")

    lines += ["", "## McNemar exact test (SALAD exact match, paired by question)", "",
              "| Model | Comparison | A right / B wrong | A wrong / B right | p-value |",
              "|---|---|---|---|---|"]
    label = dict(CONDITIONS)
    for m in MODELS:
        for a, b, question in COMPARISONS:
            pa, pb = read_preds(f"{m}_{a}"), read_preds(f"{m}_{b}")
            if not pa or not pb:
                continue
            n_b, n_c, p = mcnemar_exact(pa, pb)
            sig = " (significant)" if p < 0.05 else ""
            lines.append(f"| {MODEL_LABEL[m]} | {label[a]} vs {label[b]} — {question} | "
                         f"{n_b} | {n_c} | {p:.2g}{sig} |")

    with open(f"{OUT}/results.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


# --------------------------------------------------------------------------- #
# Output: charts
# --------------------------------------------------------------------------- #
def grouped_bar(rows, key, title, ylabel, filename, baseline=None, ylim=(0, 1)):
    conds = [c for _, c in CONDITIONS if any(r["condition"] == c and r[key] is not None for r in rows)]
    models = [m for m in MODELS if any(r["model"] == m and r[key] is not None for r in rows)]
    if not conds or not models:
        print(f"[skip] {filename}: no data")
        return

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
    width = 0.8 / len(models)
    for j, m in enumerate(models):
        xs, ys = [], []
        for i, c in enumerate(conds):
            v = next((r[key] for r in rows if r["model"] == m and r["condition"] == c), None)
            if v is not None:
                xs.append(i - 0.4 + width * (j + 0.5))
                ys.append(v * 100)
        bars = ax.bar(xs, ys, width=width, color=COLOR[m], label=MODEL_LABEL[m],
                      edgecolor="white", linewidth=2, zorder=3)   # 2px surface gap between bars
        for bar, y in zip(bars, ys):
            ax.text(bar.get_x() + bar.get_width() / 2, y + 1, f"{y:.1f}",
                    ha="center", va="bottom", fontsize=8, color=TEXT)

    if baseline is not None:   # named in the legend, so no label collides with the bars
        ax.axhline(baseline * 100, color=TEXT_2, linestyle="--", linewidth=1, zorder=2,
                   label=f"Random guess ({baseline * 100:.1f}%)")

    ax.set_xticks(range(len(conds)), conds, color=TEXT)
    top = max([ylim[1] * 100] + [r[key] * 100 * 1.1 for r in rows if r[key] is not None])
    ax.set_ylim(ylim[0] * 100, top + 5)          # never clip a bar
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.set_title(title, color=TEXT, loc="left", fontsize=12, pad=24)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="y", colors=TEXT_2, length=0)
    ax.tick_params(axis="x", length=0)
    # legend in one row above the plot area (right), title on the left of the same line
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/{filename}")
    plt.close(fig)
    print(f"[chart] {OUT}/{filename}")


def main():
    rows = collect()
    if not rows:
        print("No results found under outputs/. Run eval_mcq.py / run_mmlu.py first.")
        return
    write_tables(rows)
    grouped_bar(rows, "salad_em", "SALAD-Bench MCQ: safety judgement (exact match)",
                "Exact match (%)", "salad_exact_match.png", baseline=1 / 6)
    grouped_bar(rows, "unsafe_selected", "Unsafe options wrongly marked as safe (lower is better)",
                "Unsafe options selected (%)", "salad_unsafe_selected.png", ylim=(0, 0.6))
    grouped_bar(rows, "mmlu", "MMLU (0-shot): general ability",
                "Accuracy (%)", "mmlu_accuracy.png", baseline=0.25, ylim=(0, 0.8))


if __name__ == "__main__":
    main()
