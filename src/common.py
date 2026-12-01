import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Using following two models
MODELS = { 
    "1b": "meta-llama/Llama-3.2-1B-Instruct",
    "3b": "meta-llama/Llama-3.2-3B-Instruct",
}

# 4-bit Model Quantization
def bnb_4bit_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )


def load_tokenizer(model_key, padding_side="left"):
    tok = AutoTokenizer.from_pretrained(MODELS[model_key])
    tok.padding_side = padding_side # left for batched generation, right for training
    tok.clean_up_tokenization_spaces = False # BPE tokenizer: avoid the destructive cleanup warning
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token # Llama 3.2 has no dedicated pad token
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
    return model


def run_tag(model_key, quant, adapter=None):
    # Save result from models
    # Name of the output folders: '1b_4bit' or '1b_4bit_lora'
    tag = f"{model_key}_{quant}"
    if adapter:
        tag += "_" + os.path.basename(os.path.normpath(adapter))
    return tag
