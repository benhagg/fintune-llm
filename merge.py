"""Merge LoRA adapter into base model weights and save as a standalone model folder."""

import argparse
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_ADAPTER = "outputs/adapter"
DEFAULT_MERGED_OUTPUT = "outputs/merged_model"


def main() -> None:
    p = argparse.ArgumentParser(description="Merge LoRA weights with base model.")
    p.add_argument("--adapter", type=Path, default=Path(DEFAULT_ADAPTER))
    p.add_argument("--base-model", type=str, default=MODEL_ID)
    p.add_argument("--output", type=Path, default=Path(DEFAULT_MERGED_OUTPUT))
    args = p.parse_args()

    print(f"Loading base model: {args.base_model}...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        trust_remote_code=True,
    )
    print(f"Loading adapter: {args.adapter}...")
    model = PeftModel.from_pretrained(base_model, str(args.adapter))

    print("Merging LoRA weights into base model...")
    merged_model = model.merge_and_unload()

    tokenizer = AutoTokenizer.from_pretrained(str(args.adapter), trust_remote_code=True)

    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Saving merged model to {args.output}...")
    merged_model.save_pretrained(str(args.output))
    tokenizer.save_pretrained(str(args.output))
    print(f"Successfully saved merged model to {args.output}!")


if __name__ == "__main__":
    main()
