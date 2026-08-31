"""Step 1: LoRA fine-tune SurjoLabs/Ember-2 on a personal writing corpus for
free-form style continuation or a lightweight "Q: ...\\nA: ..." chat feel
(--format qa) — plain text either way, no ChatML/chat_template, no RAG (see
AGENTS.md Step 5 for why that fancier approach was tried and dropped).

Either way, corpus.txt is concatenated into one long token stream and
packed into contiguous BLOCK_SIZE blocks, like a standard domain-adaptation
pretrain (transformers' run_clm.py "group_texts" pattern) — NOT trained as
isolated per-line/per-example examples. The isolated-example version taught
the model to reproduce one memorized line and then have nothing learned for
what comes next; packing blocks means every training example actually
contains multiple consecutive original lines (or Q/A pairs), so the model
has to learn real transitions instead of collapsing into gibberish right
after one memorized bit ends.

--format completion (default): raw corpus lines, EOS-separated. Free-form
style continuation from any prompt.
--format qa: each line becomes "Q: <synthetic question>\\nA: <line>" (see
chat_data.format_qa_pair), EOS after each pair. Bakes in the same "Q:
...\\nA:" priming pattern that already worked via manual prompting, so the
web demo can wrap a prompt that way automatically and get a real answer
that reliably stops (via EOS or the "\\nQ:" stop-string worker.js also
checks for) instead of rambling into a fabricated next question.

    python train-lora.py [--format qa] [--epochs 15] [--merge]

Run merge_lora.py separately (Step 2) unless --merge is passed here.
"""

import argparse
import random

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)

import config
from chat_data import format_qa_pair


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", default=config.CORPUS_PATH)
    p.add_argument("--output-dir", default=config.LORA_OUTPUT_DIR)
    p.add_argument("--block-size", type=int, default=config.BLOCK_SIZE)
    p.add_argument(
        "--format",
        choices=["completion", "qa"],
        default="completion",
        help="'completion': raw corpus text. 'qa': Q:/A: pairs for chat-like priming.",
    )
    p.add_argument("--epochs", type=float, default=15)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--r", type=int, default=8)
    p.add_argument("--alpha", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--merge",
        action="store_true",
        help="also merge the adapter into the base weights afterward (Step 2)",
    )
    return p.parse_args()


def build_block_dataset(
    tokenizer, corpus_path: str, block_size: int, fmt: str = "completion", seed: int = 42
) -> Dataset:
    rng = random.Random(seed)
    all_ids = []
    with open(corpus_path, encoding="utf-8") as f:
        for line in f:
            text = line.strip()
            if len(text) < 3:
                continue
            if fmt == "qa":
                text = format_qa_pair(text, rng)
            all_ids.extend(tokenizer(text)["input_ids"])
            all_ids.append(tokenizer.eos_token_id)

    n_blocks = len(all_ids) // block_size
    if n_blocks == 0:
        raise ValueError(
            f"Corpus only produced {len(all_ids)} tokens, fewer than one "
            f"block_size={block_size}. Use a smaller --block-size."
        )
    usable = all_ids[: n_blocks * block_size]
    blocks = [usable[i : i + block_size] for i in range(0, len(usable), block_size)]
    return Dataset.from_dict({"input_ids": blocks})


def main():
    args = parse_args()
    set_seed(args.seed)

    print(f"Loading {config.MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_cuda = torch.cuda.is_available()
    bf16_ok = use_cuda and torch.cuda.is_bf16_supported()
    model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_ID,
        trust_remote_code=True,
        dtype=torch.bfloat16 if bf16_ok else torch.float32,
        device_map="auto" if use_cuda else None,
    )

    lora_config = LoraConfig(
        r=args.r,
        lora_alpha=args.alpha,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    print(f"Packing {args.corpus} (format={args.format}) into block_size={args.block_size} blocks...")
    dataset = build_block_dataset(
        tokenizer, args.corpus, args.block_size, fmt=args.format, seed=args.seed
    )
    print(f"{len(dataset)} blocks ({len(dataset) * args.block_size} tokens)")

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        logging_steps=10,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        fp16=use_cuda and not bf16_ok,
        bf16=bf16_ok,
        save_strategy="epoch",
        save_total_limit=3,
        report_to="none",
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )

    print("Starting training...")
    trainer.train()

    print(f"Saving LoRA adapter to {args.output_dir}...")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    if args.merge:
        from merge_lora import merge

        merge(adapter_dir=args.output_dir)


if __name__ == "__main__":
    main()
