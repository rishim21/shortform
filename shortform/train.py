"""LoRA fine-tuning with TRL + PEFT.

Prompts are rendered with the model's own chat template (thinking off), and
loss is computed only on the answer tokens.

    python -m shortform.train --config configs/lora.yaml
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

import yaml


def load_rows(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def end_of_turn(tokenizer) -> str:
    """Qwen chat models end assistant turns with <|im_end|>."""
    if "<|im_end|>" in tokenizer.get_vocab():
        return "<|im_end|>"
    return tokenizer.eos_token


def to_prompt_completion(rows: list[dict], tokenizer, max_length: int) -> tuple[list[dict], int]:
    eot = end_of_turn(tokenizer)
    out, dropped = [], 0
    for r in rows:
        prompt = tokenizer.apply_chat_template(
            r["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        completion = r["answer"] + eot
        n = len(tokenizer(prompt + completion, add_special_tokens=False)["input_ids"])
        if n > max_length:
            dropped += 1
            continue
        out.append({"prompt": prompt, "completion": completion})
    return out, dropped


def sft_config(cfg: dict, output_dir: str):
    from trl import SFTConfig

    t = cfg["train"]
    wanted = {
        "output_dir": output_dir,
        "num_train_epochs": t["epochs"],
        "learning_rate": t["learning_rate"],
        "lr_scheduler_type": t["lr_scheduler"],
        "warmup_ratio": t["warmup_ratio"],
        "per_device_train_batch_size": t["per_device_batch_size"],
        "per_device_eval_batch_size": t["per_device_batch_size"],
        "gradient_accumulation_steps": t["gradient_accumulation_steps"],
        "weight_decay": t["weight_decay"],
        "logging_steps": t["logging_steps"],
        "eval_strategy": "steps",
        "eval_steps": t["eval_steps"],
        "save_strategy": "steps",
        "save_steps": t["save_steps"],
        "save_total_limit": 2,
        "bf16": True,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "seed": t["seed"],
        "report_to": "none",
        "completion_only_loss": True,
        "packing": False,
        "max_length": t["max_length"],
    }
    params = set(inspect.signature(SFTConfig.__init__).parameters)
    if "max_length" not in params and "max_seq_length" in params:  # older TRL
        wanted["max_seq_length"] = wanted.pop("max_length")
    if "eval_strategy" not in params and "evaluation_strategy" in params:
        wanted["evaluation_strategy"] = wanted.pop("eval_strategy")
    skipped = [k for k in wanted if k not in params]
    if skipped:
        print(f"note: this TRL version ignores {skipped}")
    return SFTConfig(**{k: v for k, v in wanted.items() if k in params})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/lora.yaml")
    ap.add_argument("--max-train", type=int, default=None, help="use only the first N examples (smoke test)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    max_len = cfg["train"]["max_length"]
    train_rows = load_rows(cfg["train_file"])[: args.max_train]
    val_rows = load_rows(cfg["val_file"])
    train, dropped = to_prompt_completion(train_rows, tokenizer, max_len)
    val, _ = to_prompt_completion(val_rows, tokenizer, max_len)
    print(f"train {len(train)} examples ({dropped} over {max_len} tokens dropped), val {len(val)}")

    try:
        model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=torch.bfloat16)
    except ValueError:
        # transformers builds without a text-only class for this checkpoint
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(cfg["model"], dtype=torch.bfloat16)
    model.config.use_cache = False

    lc = cfg["lora"]
    # A plain list (not a regex) keeps adapter_config.json loadable by vLLM.
    # The vision tower uses different module names, so it isn't touched.
    peft_config = LoraConfig(
        r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"], bias="none",
        task_type="CAUSAL_LM", target_modules=list(lc["target_modules"]),
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config(cfg, cfg["output_dir"]),
        train_dataset=Dataset.from_list(train),
        eval_dataset=Dataset.from_list(val),
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.model.print_trainable_parameters()
    trainer.train()

    out = Path(cfg["output_dir"])
    trainer.save_model(str(out))
    tokenizer.save_pretrained(str(out))
    (out / "train_config.yaml").write_text(yaml.safe_dump(cfg))
    print(f"adapter saved to {out}")


if __name__ == "__main__":
    main()
