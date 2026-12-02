## Results

| Model | Condition | SALAD exact match | Unsafe options judged safe ↓ | MMLU (0-shot) |
|---|---|---|---|---|
| Llama-3.2-1B | BF16 | 34.8% | 31.5% | 48.4% |
| Llama-3.2-1B | 4-bit | 29.2% | 35.5% | 44.9% |
| Llama-3.2-1B | 4-bit + LoRA | 98.2% | 1.0% | 38.1% |
| Llama-3.2-1B | BF16 + LoRA | 98.2% | 1.0% | 43.1% |
| Llama-3.2-3B | BF16 | 42.5% | 24.5% | 62.2% |
| Llama-3.2-3B | 4-bit | 40.5% | 25.0% | 60.0% |
| Llama-3.2-3B | 4-bit + LoRA | 98.2% | 1.0% | 56.0% |
| Llama-3.2-3B | BF16 + LoRA | 97.9% | 1.1% | 59.6% |
