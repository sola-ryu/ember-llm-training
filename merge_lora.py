"""Step 2: fold the trained LoRA adapter back into the base weights.

Standalone so you can re-merge (e.g. after picking a different checkpoint —
mid-training checkpoints under ./ember2-lora-output/checkpoint-*/ are valid
--adapter-dir values, e.g. to roll back past a NaN-poisoned late step)
without rerunning training.

    python merge_lora.py [--adapter-dir ./ember2-lora-output] [--out ./ember2-personal-merged]
"""

import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

import config


def merge(adapter_dir: str = config.LORA_OUTPUT_DIR, out_dir: str = config.MERGED_DIR):
    print(f"Loading base model {config.MODEL_ID}...")
    base_model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_ID, trust_remote_code=True, dtype=torch.float32
    )
    # Load from the base model id, not adapter_dir: LoRA training never
    # touches the tokenizer/vocab, and per-epoch checkpoint-*/ dirs don't
    # save tokenizer files anyway (only the final output dir does).
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_ID, trust_remote_code=True)

    print(f"Loading adapter from {adapter_dir}...")
    model = PeftModel.from_pretrained(base_model, adapter_dir)

    # A NaN gradient anywhere during training poisons every LoRA tensor at
    # once (HF Trainer's grad-clip norm is a single scalar computed across
    # all params, so one NaN grad makes the clip coefficient NaN, which then
    # scales every tensor's update) and Adam's optimizer state keeps it
    # poisoned on every step after. Caught this for real once already —
    # checking here so a bad merge doesn't silently reach export/web.
    nan_params = [n for n, p in model.named_parameters() if "lora_" in n and torch.isnan(p).any()]
    if nan_params:
        raise RuntimeError(
            f"Adapter at {adapter_dir} has NaN weights in {len(nan_params)} tensor(s) "
            f"(e.g. {nan_params[0]}) — training likely hit a NaN gradient. Pick an "
            "earlier checkpoint-*/ from the same output dir instead."
        )

    print("Merging adapter into base weights...")
    merged_model = model.merge_and_unload()

    print(f"Saving merged model to {out_dir}...")
    merged_model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print("Done.")
    return out_dir


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter-dir", default=config.LORA_OUTPUT_DIR)
    p.add_argument("--out", default=config.MERGED_DIR)
    args = p.parse_args()
    merge(adapter_dir=args.adapter_dir, out_dir=args.out)
