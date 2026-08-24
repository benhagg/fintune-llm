"""Fine-tune a causal LLM from LLM.safetensors + data.json."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, TaskType, get_peft_model
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
)

from datasets import Dataset


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_WEIGHTS = "LLM.safetensors"
DEFAULT_DATA = "data.json"
DEFAULT_OUTPUT = "outputs"

TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LoRA fine-tune from safetensors + JSON.")
    p.add_argument("--data", type=Path, default=Path(DEFAULT_DATA))
    p.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Optional local safetensors file (defaults to LLM.safetensors if present, otherwise downloads from Hugging Face)",
    )
    p.add_argument("--output", type=Path, default=Path(DEFAULT_OUTPUT))
    p.add_argument("--config", type=Path, default=None, help="Optional config.json")
    p.add_argument(
        "--tokenizer",
        type=str,
        default=MODEL_ID,
        help="Folder of tokenizer files, or a Hugging Face model id",
    )
    p.add_argument(
        "--model-id",
        type=str,
        default=MODEL_ID,
        help="Hugging Face id used for config/weights when local weights are not passed",
    )
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def die(msg: str, code: int = 1) -> None:
    print(msg, file=sys.stderr)
    raise SystemExit(code)


def example_to_messages(ex: dict[str, Any]) -> list[dict[str, str]] | None:
    if "messages" in ex and isinstance(ex["messages"], list):
        return [
            {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
            for m in ex["messages"]
        ]
    if "prompt" in ex and "completion" in ex:
        return [
            {"role": "user", "content": str(ex["prompt"])},
            {"role": "assistant", "content": str(ex["completion"])},
        ]
    if "instruction" in ex:
        instruction = str(ex["instruction"]).strip()
        inp = str(ex.get("input") or "").strip()
        user = f"{instruction}\n\n{inp}".strip() if inp else instruction
        out = str(ex.get("output") or ex.get("response") or "").strip()
        return [
            {"role": "user", "content": user},
            {"role": "assistant", "content": out},
        ]
    return None


def example_to_text(ex: dict[str, Any], tokenizer: PreTrainedTokenizerBase) -> str:
    messages = example_to_messages(ex)
    if messages is not None:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        ).strip()
    if "text" in ex:
        return str(ex["text"]).strip()
    die(f"Unrecognized example keys: {sorted(ex.keys())}")


def load_examples(path: Path) -> list[Any]:
    if not path.is_file():
        die(
            f"Missing {path}. Put a JSON array of examples there "
            f"(see example_data.json), or pass --data."
        )
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        for key in ("data", "examples", "samples"):
            if key in raw and isinstance(raw[key], list):
                raw = raw[key]
                break
    if not isinstance(raw, list) or not raw:
        die(f"{path} must be a non-empty JSON array of objects.")
    return raw


def examples_to_texts(
    raw: list[Any], tokenizer: PreTrainedTokenizerBase
) -> list[str]:
    texts = [example_to_text(item, tokenizer) for item in raw]
    texts = [t for t in texts if t]
    if not texts:
        die("Training file produced no usable strings.")
    return texts


def tensor_keys(path: Path) -> list[str]:
    with safe_open(str(path), framework="pt") as fh:
        return list(fh.keys())


def read_tensor(path: Path, key: str) -> torch.Tensor:
    with safe_open(str(path), framework="pt") as fh:
        return fh.get_tensor(key)


def first_key(keys: list[str], *needles: str) -> str | None:
    for k in keys:
        if all(n in k for n in needles):
            return k
    return None


def count_layers(keys: list[str]) -> int:
    idxs: set[int] = set()
    for k in keys:
        m = re.search(r"(?:layers|h|layer)\.(\d+)\.", k)
        if m:
            idxs.add(int(m.group(1)))
    return (max(idxs) + 1) if idxs else 0


def infer_config(weights: Path, keys: list[str]) -> Any:
    from transformers import GPT2Config, LlamaConfig, Qwen2Config

    n_layers = count_layers(keys)

    embed_key = first_key(keys, "embed_tokens", "weight") or first_key(
        keys, "wte", "weight"
    )
    if embed_key is None:
        die(
            "Could not find an embedding matrix in the safetensors file.\n"
            f"First keys: {keys[:12]}"
        )
    vocab, hidden = read_tensor(weights, embed_key).shape

    q_key = first_key(keys, "q_proj", "weight") or first_key(keys, "c_attn", "weight")
    k_key = first_key(keys, "k_proj", "weight")
    gate_key = first_key(keys, "gate_proj", "weight") or first_key(
        keys, "c_fc", "weight"
    )

    if q_key and "c_attn" in q_key:
        # GPT-2 fused qkv: [hidden, 3 * hidden]
        w = read_tensor(weights, q_key)
        n_heads = hidden // 64 if hidden % 64 == 0 else 12
        return GPT2Config(
            vocab_size=vocab,
            n_embd=hidden,
            n_layer=n_layers or 12,
            n_head=n_heads,
            n_inner=int(read_tensor(weights, gate_key).shape[1]) if gate_key else None,
        )

    if q_key is None or n_layers == 0:
        die(
            "Could not infer architecture from tensor names. "
            "Drop a config.json next to the weights (Hugging Face format)."
        )

    q_out, q_in = read_tensor(weights, q_key).shape
    if q_in != hidden:
        q_out, q_in = q_in, q_out
    head_dim = 128 if q_out % 128 == 0 else (64 if q_out % 64 == 0 else 128)
    n_heads = max(1, q_out // head_dim)
    n_kv = n_heads
    if k_key:
        k_out = read_tensor(weights, k_key).shape[0]
        if k_out == hidden:
            k_out = read_tensor(weights, k_key).shape[1]
        if k_out % head_dim == 0:
            n_kv = max(1, k_out // head_dim)

    intermediate = hidden * 4
    if gate_key:
        g = read_tensor(weights, gate_key)
        intermediate = int(g.shape[0] if g.shape[1] == hidden else g.shape[1])

    kwargs = dict(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=intermediate,
        num_hidden_layers=n_layers,
        num_attention_heads=n_heads,
        num_key_value_heads=n_kv,
        rms_norm_eps=1e-5,
        tie_word_embeddings=not any("lm_head" in k for k in keys),
    )

    if any("q_norm" in k or "qwen" in k.lower() for k in keys) or any(
        k.startswith("model.layers") and "q_proj" in k for k in keys
    ):
        # Qwen2 and Llama share this layout; Qwen2 is a safe default for many small drops.
        if any("q_norm" in k for k in keys) or any("model.layers.0.mlp.gate_proj" in k for k in keys):
            try:
                return Qwen2Config(**kwargs)
            except TypeError:
                pass
    return LlamaConfig(**kwargs)


def resolve_weights(weights_arg: Path | None) -> Path | None:
    if weights_arg is not None:
        if weights_arg.is_file():
            return weights_arg
        die(f"Specified weights file not found: {weights_arg}")
    default_path = Path(DEFAULT_WEIGHTS)
    if default_path.is_file():
        return default_path
    return None


def resolve_config(weights: Path | None, explicit: Path | None, model_id: str) -> Any:
    candidates: list[Path] = []
    if explicit:
        candidates.append(explicit)
    if weights:
        candidates.append(weights.parent / "config.json")
    for path in candidates:
        if path.is_dir():
            print(f"Using config from {path}")
            return AutoConfig.from_pretrained(str(path), trust_remote_code=True)
        if path.is_file():
            print(f"Using config: {path}")
            return AutoConfig.from_pretrained(str(path.parent), trust_remote_code=True)
    print(f"Loading config from {model_id}")
    return AutoConfig.from_pretrained(model_id, trust_remote_code=True)


def resolve_tokenizer(weights: Path | None, explicit: str) -> PreTrainedTokenizerBase:
    if weights is not None:
        folder = weights.parent
        if any((folder / name).is_file() for name in TOKENIZER_FILES):
            print(f"Loading tokenizer from local folder: {folder}")
            tok = AutoTokenizer.from_pretrained(str(folder), trust_remote_code=True)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token or tok.unk_token
            return tok
    print(f"Loading tokenizer: {explicit}")
    tok = AutoTokenizer.from_pretrained(explicit, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.unk_token
    return tok


def remap_state_dict(state: dict[str, torch.Tensor], model: torch.nn.Module) -> dict[str, torch.Tensor]:
    model_keys = set(model.state_dict().keys())
    if set(state).issubset(model_keys) or len(set(state) & model_keys) > len(state) * 0.5:
        return state

    remapped: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        for candidate in (key, f"model.{key}", key.removeprefix("model.")):
            if candidate in model_keys:
                remapped[candidate] = value
                break
        else:
            remapped[key] = value
    return remapped


def load_model(weights: Path | None, config: Any, model_id: str) -> torch.nn.Module:
    if weights is not None:
        print(f"Building model from config ({config.model_type})...")
        model = AutoModelForCausalLM.from_config(config)
        print(f"Loading local weights: {weights}")
        state = load_file(str(weights))
        state = remap_state_dict(state, model)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing:
            print(f"Missing {len(missing)} keys (showing up to 8): {missing[:8]}")
        if unexpected:
            print(f"Unexpected {len(unexpected)} keys (showing up to 8): {unexpected[:8]}")
        return model
    else:
        print(f"Downloading/loading base model weights from Hugging Face: {model_id}...")
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            config=config,
            trust_remote_code=True,
        )
        return model


def pick_lora_targets(model: torch.nn.Module) -> list[str]:
    names = {n.split(".")[-1] for n, _ in model.named_modules()}
    preferred = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "c_attn",
        "c_proj",
        "c_fc",
    ]
    found = [n for n in preferred if n in names]
    if found:
        return found
    linear_like = [
        n.split(".")[-1]
        for n, m in model.named_modules()
        if m.__class__.__name__ in {"Linear", "Conv1D"}
    ]
    unique = sorted(set(linear_like))
    if not unique:
        die("Could not find Linear layers to attach LoRA to.")
    return unique[:8]


def pick_device_args() -> dict[str, Any]:
    if torch.cuda.is_available():
        return {
            "fp16": not torch.cuda.is_bf16_supported(),
            "bf16": torch.cuda.is_bf16_supported(),
        }
    return {"use_cpu": True}


def main() -> None:
    args = parse_args()
    weights_path = resolve_weights(args.weights)

    raw = load_examples(args.data)
    print(f"Loaded {len(raw)} examples from {args.data}")

    config = resolve_config(weights_path, args.config, args.model_id)
    tokenizer = resolve_tokenizer(weights_path, args.tokenizer)
    texts = examples_to_texts(raw, tokenizer)

    if getattr(config, "vocab_size", None) and len(tokenizer) != config.vocab_size:
        print(
            f"Warning: tokenizer size {len(tokenizer)} != model vocab {config.vocab_size}. "
            "Use a tokenizer that matches these weights."
        )

    model = load_model(weights_path, config, args.model_id)
    vocab_size = getattr(config, "vocab_size", 0)
    if len(tokenizer) > vocab_size:
        model.resize_token_embeddings(len(tokenizer))
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    targets = pick_lora_targets(model)
    print(f"LoRA target modules: {targets}")
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=targets,
            bias="none",
        ),
    )
    model.print_trainable_parameters()

    def tokenize_batch(batch: dict[str, list[str]]) -> dict[str, Any]:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=args.max_length,
            padding=False,
        )

    ds = Dataset.from_dict({"text": texts}).map(
        tokenize_batch, batched=True, remove_columns=["text"]
    )

    device_kwargs = pick_device_args()
    args.output.mkdir(parents=True, exist_ok=True)
    training = TrainingArguments(
        output_dir=str(args.output),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        logging_steps=1,
        save_strategy="epoch",
        report_to=[],
        seed=args.seed,
        remove_unused_columns=False,
        dataloader_pin_memory=torch.cuda.is_available(),
        **device_kwargs,
    )

    trainer = Trainer(
        model=model,
        args=training,
        train_dataset=ds,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )
    trainer.train()
    trainer.save_model(str(args.output / "adapter"))
    tokenizer.save_pretrained(str(args.output / "adapter"))
    print(f"Saved LoRA adapter to {args.output / 'adapter'}")


if __name__ == "__main__":
    main()
