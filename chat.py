"""Interactive terminal chat with your fine-tuned LoRA model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_ADAPTER = "outputs/adapter"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Chat with your fine-tuned LoRA model.")
    p.add_argument("--adapter", type=Path, default=Path(DEFAULT_ADAPTER))
    p.add_argument("--base-model", type=str, default=MODEL_ID)
    p.add_argument("--system", type=str, default="You are a helpful assistant.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if not args.adapter.exists():
        print(f"Error: Adapter path {args.adapter} does not exist.", file=sys.stderr)
        sys.exit(1)

    print(f"Loading base model: {args.base_model}...")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )

    print(f"Loading LoRA adapter: {args.adapter}...")
    model = PeftModel.from_pretrained(model, str(args.adapter))
    tokenizer = AutoTokenizer.from_pretrained(str(args.adapter), trust_remote_code=True)

    print("\n" + "=" * 50)
    print("Fine-Tuned Model Interactive Chat Session")
    print("Type 'exit', 'quit', or 'q' to end.")
    print("=" * 50 + "\n")

    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})

    while True:
        try:
            user_input = input("\nUser > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting chat.")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "q"):
            print("Exiting chat.")
            break

        messages.append({"role": "user", "content": user_input})
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = tokenizer(prompt, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.to("cuda") for k, v in inputs.items()}

        print("Assistant > ", end="", flush=True)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )

        response_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        response_text = tokenizer.decode(response_tokens, skip_special_tokens=True).strip()
        print(response_text)
        messages.append({"role": "assistant", "content": response_text})


if __name__ == "__main__":
    main()
