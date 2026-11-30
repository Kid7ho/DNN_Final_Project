"""
Shared helpers: model names, 4-bit config, and model/tokenizer loading.
Used by eval_mcq.py, train_lora.py and demo.py so every script loads models the same way.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODELS = {
    "1b": "meta-llama/Llama-3.2-1B-Instruct",
    "3b": "meta-llama/Llama-3.2-3B-Instruct",
}


def bnb_4bit_config():
    """Standard QLoRA 4-bit setting: NF4 + double quantization, bf16 compute."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )


def load_tokenizer(model_key, padding_side="left"):
    tok = AutoTokenizer.from_pretrained(MODELS[model_key])
    tok.padding_side = padding_side      # left for batched generation, right for training
    tok.clean_up_tokenization_spaces = False   # BPE tokenizer: avoid the destructive cleanup warning
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token    # Llama 3.2 has no dedicated pad token
    return tok


def load_model(model_key, quant, adapter=None):
    model_id = MODELS[model_key]

    if quant == "bf16":
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="auto"
        )
    elif quant == "4bit":
        model = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=bnb_4bit_config(), device_map="auto"
        )
    else:
        raise ValueError(f"unknown quant: {quant}")

    if adapter:
        from peft import PeftModel
        # Keep the adapter separate (NOT merged) so the base keeps its 4-bit weights.
        model = PeftModel.from_pretrained(model, adapter)
        print(f"[model] loaded LoRA adapter: {adapter}")

    model.eval()
    print(f"[model] {model_id} | quant={quant} | "
          f"memory={model.get_memory_footprint() / 1e9:.2f} GB")
    return model


def run_tag(model_key, quant, adapter=None):
    """Name used for output folders, e.g. '1b_4bit' or '1b_4bit_lora'."""
    import os
    tag = f"{model_key}_{quant}"
    if adapter:
        tag += "_" + os.path.basename(os.path.normpath(adapter))
    return tag
