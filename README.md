# Local LLM fine-tune

Run the fine-tuning script:

1. `data.json` — training examples (already included)
2. `LLM.safetensors` (Optional) — local weights file. If not provided or present, the script automatically downloads `Qwen/Qwen2.5-0.5B-Instruct` from Hugging Face Hub!

The script is locked to `Qwen/Qwen2.5-0.5B-Instruct` for config, tokenizer, and chat formatting.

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

Prompt/completion, instruction, and messages examples are wrapped with Qwen's chat template.

## Useful flags

```powershell
python finetune.py --data data.json --weights LLM.safetensors --epochs 3 --batch-size 1 --lr 2e-4 --lora-r 16
```
