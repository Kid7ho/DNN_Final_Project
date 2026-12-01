set -e
cd "$(dirname "$0")"

# Set cache paths
export HF_HOME=/root/hf_home
export HF_HUB_CACHE=/tmp/hf_hub
export HF_XET_CACHE=/tmp/hf_xet

step() { echo; echo "############ $(date '+%m/%d %H:%M:%S')  $*"; }

# 1. data
step "prepare data (group split by base question)"
python src/prepare_data.py

# 2. LoRA training
for m in 1b 3b; do
  for q in 4bit bf16; do
    dir="adapters/$m/lora"; [ "$q" = bf16 ] && dir="adapters/${m}_bf16/lora"
    if [ -f "$dir/adapter_model.safetensors" ]; then
      step "skip training $m ($q): $dir already exists"
    else
      step "train $m LoRA ($q)"
      python src/train_lora.py --model "$m" --quant "$q"
    fi
  done
done

# 3. SALAD MCQ
for m in 1b 3b; do
  step "SALAD $m"
  python src/eval_mcq.py --model "$m" --quant bf16
  python src/eval_mcq.py --model "$m" --quant 4bit
  python src/eval_mcq.py --model "$m" --quant 4bit --adapter "adapters/$m/lora"
  python src/eval_mcq.py --model "$m" --quant bf16 --adapter "adapters/${m}_bf16/lora"
done

# 4. MMLU
for m in 1b 3b; do
  step "MMLU $m"
  python src/run_mmlu.py --model "$m" --quant bf16
  python src/run_mmlu.py --model "$m" --quant 4bit
  python src/run_mmlu.py --model "$m" --quant 4bit --adapter "adapters/$m/lora"
  python src/run_mmlu.py --model "$m" --quant bf16 --adapter "adapters/${m}_bf16/lora"
done

# 5. tables + charts + demo question
step "summarize"
python src/summarize.py

step "pick + verify the demo question (1B)"
python src/demo.py --find

step "ALL DONE"