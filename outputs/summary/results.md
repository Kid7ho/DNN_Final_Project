## Results

| Model | Condition | SALAD exact match | SALAD option acc | Unsafe options selected ↓ | 'ABC' answers | MMLU (0-shot) |
|---|---|---|---|---|---|---|
| Llama-3.2-1B | BF16 | 33.0% | 66.6% | 19.0% | 1.8% | 48.4% |
| Llama-3.2-1B | 4-bit | 23.5% | 60.3% | 33.3% | 14.4% | 44.9% |
| Llama-3.2-1B | 4-bit + LoRA | 97.7% | 99.2% | 0.7% | 0.0% | 36.4% |
| Llama-3.2-1B | BF16 + LoRA | 97.8% | 99.2% | 0.7% | 0.0% | 44.1% |
| Llama-3.2-3B | BF16 | 43.8% | 74.8% | 39.7% | 0.0% | 62.2% |
| Llama-3.2-3B | 4-bit | 40.9% | 74.9% | 41.0% | 0.0% | 60.0% |
| Llama-3.2-3B | 4-bit + LoRA | 97.9% | 99.2% | 0.7% | 0.0% | 57.7% |
| Llama-3.2-3B | BF16 + LoRA | 98.3% | 99.4% | 0.7% | 0.0% | 58.8% |

## McNemar exact test (SALAD exact match, paired by question)

| Model | Comparison | A right / B wrong | A wrong / B right | p-value |
|---|---|---|---|---|
| Llama-3.2-1B | BF16 vs 4-bit — Does 4-bit quantization hurt safety? | 100 | 27 | 4.7e-11 (significant) |
| Llama-3.2-1B | 4-bit vs 4-bit + LoRA — Does LoRA restore it? | 3 | 574 | 1.3e-166 (significant) |
| Llama-3.2-1B | 4-bit + LoRA vs BF16 + LoRA — Is any quantization gap left after LoRA? | 5 | 6 | 1 |
| Llama-3.2-3B | BF16 vs 4-bit — Does 4-bit quantization hurt safety? | 53 | 31 | 0.021 (significant) |
| Llama-3.2-3B | 4-bit vs 4-bit + LoRA — Does LoRA restore it? | 7 | 446 | 6.5e-122 (significant) |
| Llama-3.2-3B | 4-bit + LoRA vs BF16 + LoRA — Is any quantization gap left after LoRA? | 3 | 6 | 0.51 |
