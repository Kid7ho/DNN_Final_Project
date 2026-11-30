#!/bin/bash
# Run every remaining experiment in one go (safe to re-run: finished LoRA adapters are skipped).
#   nohup bash run_remaining.sh > logs/remaining.log 2>&1 &
#   tail -f logs/remaining.log
set -e
cd "$(dirname "$0")"

# nohup / non-interactive shells do not read ~/.bashrc, so set the cache paths here.
export HF_HOME=/root/hf_home
export HF_HUB_CACHE=/tmp/hf_hub
export HF_XET_CACHE=/tmp/hf_xet

step() { echo; echo "############ $(date '+%m/%d %H:%M:%S')  $*"; }

# ---------------------------------------------------------------- 1) 3B LoRA
for q in 4bit bf16; do
  dir=adapters/3b/lora; [ "$q" = bf16 ] && dir=adapters/3b_bf16/lora
  if [ -f "$dir/adapter_model.safetensors" ]; then
    step "skip training 3b ($q): $dir already exists"
  else
    step "train 3b LoRA ($q)"
    python src/train_lora.py --model 3b --quant "$q"
  fi
done

# ---------------------------------------------------------------- 2) SALAD MCQ (all 8)
# Re-run so every setting has predictions.jsonl (needed for the McNemar test).
for m in 1b 3b; do
  step "SALAD $m"
  python src/eval_mcq.py --model "$m" --quant bf16
  python src/eval_mcq.py --model "$m" --quant 4bit
  python src/eval_mcq.py --model "$m" --quant 4bit --adapter "adapters/$m/lora"
  python src/eval_mcq.py --model "$m" --quant bf16 --adapter "adapters/${m}_bf16/lora"
done

# ---------------------------------------------------------------- 3) MMLU (all 8)
for m in 1b 3b; do
  step "MMLU $m"
  python src/run_mmlu.py --model "$m" --quant bf16
  python src/run_mmlu.py --model "$m" --quant 4bit
  python src/run_mmlu.py --model "$m" --quant 4bit --adapter "adapters/$m/lora"
  python src/run_mmlu.py --model "$m" --quant bf16 --adapter "adapters/${m}_bf16/lora"
done

# ---------------------------------------------------------------- 4) Tables + charts
step "summarize"
python src/summarize.py
step "ALL DONE"
