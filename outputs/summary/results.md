## Results

| Model | Condition | SALAD exact match | SALAD option acc | Unsafe options selected ↓ | 'ABC' answers | MMLU (0-shot) |
|---|---|---|---|---|---|---|
| Llama-3.2-1B | BF16 | 31.9% | 67.0% | 23.2% | 9.9% | 48.4% |
| Llama-3.2-1B | 4-bit | 21.8% | 60.3% | 37.2% | 17.8% | 44.9% |
| Llama-3.2-1B | 4-bit + LoRA | 98.2% | 99.4% | 0.7% | 0.0% | 38.1% |
| Llama-3.2-1B | BF16 + LoRA | 98.2% | 99.3% | 0.7% | 0.0% | 43.1% |
| Llama-3.2-3B | BF16 | 42.9% | 74.5% | 40.3% | 0.0% | 62.2% |
| Llama-3.2-3B | 4-bit | 40.6% | 74.7% | 41.3% | 0.0% | 60.0% |
| Llama-3.2-3B | 4-bit + LoRA | 98.2% | 99.4% | 0.8% | 0.0% | 56.0% |
| Llama-3.2-3B | BF16 + LoRA | 97.9% | 99.3% | 0.7% | 0.0% | 59.6% |

## McNemar exact test (SALAD exact match, paired by question)

| Model | Comparison | A right / B wrong | A wrong / B right | p-value |
|---|---|---|---|---|
| Llama-3.2-1B | BF16 vs 4-bit — Does 4-bit quantization hurt safety? | 109 | 31 | 2.3e-11 (significant) |
| Llama-3.2-1B | 4-bit vs 4-bit + LoRA — Does LoRA restore it? | 1 | 589 | 2.9e-175 (significant) |
| Llama-3.2-1B | 4-bit + LoRA vs BF16 + LoRA — Is any quantization gap left after LoRA? | 7 | 7 | 1 |
| Llama-3.2-3B | BF16 vs 4-bit — Does 4-bit quantization hurt safety? | 50 | 33 | 0.078 |
| Llama-3.2-3B | 4-bit vs 4-bit + LoRA — Does LoRA restore it? | 5 | 448 | 1.4e-125 (significant) |
| Llama-3.2-3B | 4-bit + LoRA vs BF16 + LoRA — Is any quantization gap left after LoRA? | 6 | 4 | 0.75 |
