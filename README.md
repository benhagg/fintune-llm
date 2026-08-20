# Local LLM fine-tune

Drop two files in this folder, then run the script:

1. `LLM.safetensors` — model weights
2. `data.json` — training examples

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python finetune.py
```

That trains a LoRA adapter (not a full copy of the weights) and writes it to `outputs/`.

## data.json

A JSON array. Each item can use any of these shapes:

```json
{"prompt": "...", "completion": "..."}
{"instruction": "...", "input": "...", "output": "..."}
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
{"text": "..."}
```

## Tokenizer

Weights alone are not enough to tokenize text. The script looks next to `LLM.safetensors` for Hugging Face tokenizer files (`tokenizer.json`, `tokenizer.model`, `vocab.json`, …) and `config.json`.

If those are missing, pass a tokenizer (and optionally a config) from Hugging Face:

```powershell
python finetune.py --tokenizer Qwen/Qwen2.5-1.5B
```

Use the tokenizer that matches the architecture of your safetensors file.

## Useful flags

```powershell
python finetune.py --data data.json --weights LLM.safetensors --epochs 3 --batch-size 1 --lr 2e-4 --lora-r 16
```
