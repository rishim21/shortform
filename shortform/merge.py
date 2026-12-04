"""Merge the LoRA adapter into the base weights.

Only needed if your vLLM version can't serve the adapter directly.

    python -m shortform.merge --adapter runs/shortform-lora --out runs/shortform-merged
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--adapter", default="runs/shortform-lora")
    ap.add_argument("--out", default="runs/shortform-merged")
    args = ap.parse_args()

    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.save_pretrained(args.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.base).save_pretrained(args.out)

    # keep the base repo's chat template / processor files so serving matches training
    src = Path(snapshot_download(args.base, allow_patterns=["*.json", "*.jinja", "*.txt"]))
    for f in src.iterdir():
        dst = Path(args.out) / f.name
        if not dst.exists() and f.name not in {"model.safetensors.index.json"}:
            shutil.copy(f, dst)
    print(f"merged model saved to {args.out}")


if __name__ == "__main__":
    main()
